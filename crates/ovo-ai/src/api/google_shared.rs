// Ported from earendil-works/pi packages/ai/src/api/google-generative-ai.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/api/google-shared.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/api/google-vertex.ts (MIT).
//! Shared helpers of the `google-generative-ai` and `google-vertex`
//! adapters (upstream `api/google-shared.ts`).
//!
//! Also ported here: the `@google/genai` SDK's wire transformation
//! (`generateContentParametersToMldev`/`generateContentParametersToVertex`
//! and their config/part converters) that turns pi's
//! `GenerateContentParameters` into the exact request body bytes. The SDK
//! layer is ported as [`wire`]: pi's `onPayload` replacement is fed
//! through the same converter the SDK would apply, so byte parity holds
//! for hook output too. The content, part, function-call/response and
//! tool-config tables are complete and ordered. `tools` and nested
//! configuration objects outside those tables are copied unchanged rather
//! than recursively allow-listed; the converter still applies the SDK's
//! top-level ordering, renames and variant rejections.

use std::sync::LazyLock;

use serde_json::{Map, Value, json};

use crate::api::constrained_sampling::{
    resolve_json_schema_strict_sampling, resolve_tool_parameters,
};
use crate::text::{js_trim, sanitize_surrogates};
use crate::transcript::{
    TranscriptContext, collapse_system_messages, get_initial_system_message,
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

/// The upstream model patterns, compiled once. Rust regexes use `[0-9]`
/// for upstream's `\d` so ASCII digit semantics stay identical.
static GEMINI_MAJOR_VERSION_PATTERN: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"gemini(?:-live)?-([0-9]+)").ok());
static GEMINI3_PRO_FLASH_PATTERN: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"gemini-3(?:\.[0-9]+)?-(?:pro|flash)").ok());
static GEMMA4_PATTERN: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"gemma-?4").ok());

fn matches(pattern: &LazyLock<Option<regex::Regex>>, text: &str) -> bool {
    pattern
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(text))
}

/// The Gemini major version of the model id (`getGeminiMajorVersion`),
/// unanchored like upstream: `gemini(?:-live)?-([0-9]+)`.
#[must_use]
pub fn gemini_major_version(model_id: &str) -> Option<u64> {
    let lower = model_id.to_lowercase();
    let captures = GEMINI_MAJOR_VERSION_PATTERN
        .as_ref()
        .and_then(|pattern| pattern.captures(&lower))?;
    captures.get(1)?.as_str().parse().ok()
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

/// `/gemini-3(?:\.[0-9]+)?-(?:pro|flash)/`.
fn gemini3_pro_flash(id: &str) -> bool {
    matches(&GEMINI3_PRO_FLASH_PATTERN, id)
}

/// `/gemma-?4/` — an occurrence of `gemma` followed by an optional dash
/// and a `4`.
fn gemma4(id: &str) -> bool {
    matches(&GEMMA4_PATTERN, id)
}

/// `toGoogleThinkingLevel`.
#[must_use]
pub const fn to_google_thinking_level(
    level: ResolvedGoogleThinkingLevel,
) -> GoogleApiThinkingLevel {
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
        // Upstream tiers Max with High — the budget table has no Max row.
        ThinkingLevel::Xhigh | ThinkingLevel::High | ThinkingLevel::Max => "high",
        ThinkingLevel::Minimal => "minimal",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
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
///
/// # Errors
/// Upstream's unsupported thinking-level mapping error; it is not replaced
/// by a zero budget.
pub fn disabled_google_thinking_config(model: &Model) -> Result<Map<String, Value>, String> {
    let mut config = Map::new();
    if !uses_google_thinking_level(model) {
        config.insert("thinkingBudget".into(), Value::from(0));
        return Ok(config);
    }
    let fallback =
        crate::cost::clamp_thinking_level(model, crate::types::model::ModelThinkingLevel::Off);
    let Some(level) = fallback.thinking() else {
        config.insert("thinkingBudget".into(), Value::from(0));
        return Ok(config);
    };
    let resolved = resolve_google_thinking_level(model, level)?;
    config.insert(
        "thinkingLevel".into(),
        Value::from(to_google_thinking_level(resolved).as_str()),
    );
    Ok(config)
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
        && signature.len().is_multiple_of(4)
        && signature
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '_' | '-' | '='))
        && signature.matches('=').count() <= 2
        && signature.find('=').is_none_or(|first| {
            signature[first..].chars().all(|c| c == '=') && signature.len() - first <= 2
        })
}

/// `resolveThoughtSignature`: same-provider/model valid signatures only.
fn resolve_thought_signature(
    same_provider_and_model: bool,
    signature: Option<&str>,
) -> Option<&str> {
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

/// One assistant block to its wire part — `None` when upstream's rules
/// drop it (unsigned empty text/thinking). Foreign signatures survive
/// only through `resolve_thought_signature`.
fn convert_assistant_block(
    block: &AssistantContentBlock,
    same: bool,
    requires_id: bool,
) -> Option<Value> {
    match block {
        AssistantContentBlock::Text(text) => {
            let signature = resolve_thought_signature(same, text.text_signature.as_deref());
            if js_trim(&text.text).is_empty() && signature.is_none() {
                return None;
            }
            let mut part = Map::new();
            part.insert("text".into(), Value::from(sanitize_surrogates(&text.text)));
            if let Some(signature) = signature {
                part.insert("thoughtSignature".into(), Value::from(signature));
            }
            Some(Value::Object(part))
        }
        AssistantContentBlock::Thinking(thinking) => {
            if !same {
                if js_trim(&thinking.thinking).is_empty() {
                    return None;
                }
                return Some(json!({ "text": sanitize_surrogates(&thinking.thinking) }));
            }
            let signature = resolve_thought_signature(same, thinking.thinking_signature.as_deref());
            if js_trim(&thinking.thinking).is_empty() && signature.is_none() {
                return None;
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
            Some(Value::Object(part))
        }
        AssistantContentBlock::ToolCall(call) => {
            let signature = resolve_thought_signature(same, call.thought_signature.as_deref());
            let mut function_call = Map::new();
            function_call.insert("name".into(), Value::from(call.name.clone()));
            function_call.insert("args".into(), Value::Object(call.arguments.clone()));
            if requires_id {
                function_call.insert("id".into(), Value::from(call.id.clone()));
            }
            let mut part = Map::new();
            part.insert("functionCall".into(), Value::Object(function_call));
            if let Some(signature) = signature {
                part.insert("thoughtSignature".into(), Value::from(signature));
            }
            Some(Value::Object(part))
        }
    }
}

/// `convertMessages`: the transcript as Gemini `Content[]` in pi's
/// construction key order (the SDK reordering happens in [`wire`]).
#[must_use]
pub fn convert_messages(model: &Model, context: &TranscriptContext) -> Vec<Value> {
    let collapsed = collapse_system_messages(context);
    convert_collapsed_messages(model, collapsed.messages())
}

fn convert_collapsed_messages(model: &Model, messages: &[Message]) -> Vec<Value> {
    let conversation = without_initial_system_message(messages);
    let mut contents: Vec<Value> = Vec::new();
    let requires_id = requires_tool_call_id(&model.id);
    let normalize =
        |id: &str, _model: &Model, _assistant: &crate::types::message::AssistantMessage| {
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
    let normalizer: Option<crate::transform::NormalizeToolCallId<'_>> =
        requires_id.then_some(&normalize);
    let transformed = crate::transform::transform_messages(conversation, model, normalizer);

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
                            UserContentBlock::Text(text) => parts.push(json!({
                                "text": sanitize_surrogates(&text.text)
                            })),
                            UserContentBlock::Image(image) => parts.push(inline_data_part(image)),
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
                let same_provider = assistant.provider == model.provider;
                // `assistant.model` is the model *id* string upstream echoes,
                // so the pairing with `model.id` is correct, not transposed.
                let same = same_provider && assistant.model == model.id;
                parts.extend(
                    assistant
                        .content
                        .iter()
                        .filter_map(|block| convert_assistant_block(block, same, requires_id)),
                );
                if parts.is_empty() {
                    continue;
                }
                contents.push(content("model", parts));
            }
            Message::ToolResult(result) => {
                push_tool_result(&mut contents, result, model, requires_id);
            }
            _ => {}
        }
    }
    contents
}

/// One user turn ends in a function response when its parts hold one —
/// Cloud Code Assist requires all responses merged into that turn.
fn is_function_response_turn(last: &Value) -> bool {
    last.get("role").and_then(Value::as_str) == Some("user")
        && last
            .get("parts")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part.get("functionResponse").is_some())
            })
}

/// `ToolResult` — one `functionResponse` part, merged into a trailing
/// function-response turn when present, plus the legacy image follow-up
/// turn for models without multimodal function responses.
fn push_tool_result(
    contents: &mut Vec<Value>,
    result: &crate::types::message::ToolResultMessage,
    model: &Model,
    requires_id: bool,
) {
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
    let mut image_parts: Vec<Value> = images.iter().map(|image| inline_data_part(image)).collect();
    let mut function_response = Map::new();
    function_response.insert("name".into(), Value::from(result.tool_name.clone()));
    let key = if result.is_error { "error" } else { "output" };
    function_response.insert("response".into(), json!({ key: response_value }));
    if has_images && multimodal {
        function_response.insert(
            "parts".into(),
            Value::from(std::mem::take(&mut image_parts)),
        );
    }
    if requires_id {
        function_response.insert("id".into(), Value::from(result.tool_call_id.clone()));
    }
    let response_part = json!({ "functionResponse": Value::Object(function_response) });

    // Cloud Code Assist requires all function responses in one user
    // turn: merge into a trailing function-response turn. Mergeable
    // implies the parts array exists, so extraction cannot fail.
    if contents.last().is_some_and(is_function_response_turn) {
        if let Some(parts) = contents
            .last_mut()
            .and_then(|last| last.get_mut("parts"))
            .and_then(Value::as_array_mut)
        {
            parts.push(response_part);
        }
    } else {
        contents.push(content("user", vec![response_part]));
    }
    if has_images && !multimodal {
        let mut follow = vec![json!({ "text": "Tool result image:" })];
        follow.extend(image_parts);
        contents.push(content("user", follow));
    }
}

fn inline_data_part(image: &crate::types::content::ImageContent) -> Value {
    json!({
        "inlineData": {
            "mimeType": image.mime_type,
            "data": image.data,
        }
    })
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
#[must_use]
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
#[must_use]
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
                && matches!(
                    result.get("const"),
                    Some(Value::String(_) | Value::Number(_))
                )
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
    convert_tools_with_strict(tools, use_parameters, supports_strict_mode)
        .map(|converted| converted.map(|(value, _)| value))
}

fn convert_tools_with_strict(
    tools: &[Tool],
    use_parameters: bool,
    supports_strict_mode: bool,
) -> Result<Option<(Value, bool)>, String> {
    if tools.is_empty() {
        return Ok(None);
    }
    let mut declarations = Vec::with_capacity(tools.len());
    let mut use_strict = false;
    for tool in tools {
        let resolved = resolve_tool_parameters(tool, supports_strict_mode, None)
            .map_err(|error| error.to_string())?;
        if resolved.strict == Some(true) {
            use_strict = true;
        }
        let mut declaration = Map::new();
        declaration.insert("name".into(), Value::from(tool.name.clone()));
        declaration.insert("description".into(), Value::from(tool.description.clone()));
        if use_parameters {
            declaration.insert(
                "parameters".into(),
                sanitize_for_open_api(&Value::Object(resolved.parameters)),
            );
        } else {
            declaration.insert(
                "parametersJsonSchema".into(),
                rewrite_const_as_enum(&Value::Object(resolved.parameters), false),
            );
        }
        declarations.push(Value::Object(declaration));
    }
    Ok(Some((
        Value::from(vec![json!({ "functionDeclarations": declarations })]),
        use_strict,
    )))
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

fn function_calling_mode(tool_choice: Option<&str>, use_strict: bool) -> Option<&'static str> {
    match tool_choice {
        Some(choice @ ("none" | "any")) => Some(map_tool_choice(choice)),
        _ if use_strict => Some("VALIDATED"),
        _ => tool_choice.map(map_tool_choice),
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
    Ok(function_calling_mode(tool_choice, use_strict))
}

/// `formatGooglePromptBlockError`.
#[must_use]
pub fn format_google_prompt_block_error(provider_name: &str, feedback: &Value) -> String {
    prompt_block_error(provider_name, feedback, &str::to_owned)
}

fn prompt_block_error(
    provider_name: &str,
    feedback: &Value,
    field: &dyn Fn(&str) -> String,
) -> String {
    let reason = feedback
        .get("blockReason")
        .and_then(Value::as_str)
        .map_or_else(|| "unknown reason".into(), field);
    let mut details = vec![format!("{provider_name} prompt blocked: {reason}")];
    if let Some(message) = feedback.get("blockReasonMessage").and_then(Value::as_str) {
        details.push(field(message));
    }
    if let Some(ratings) = feedback
        .get("safetyRatings")
        .and_then(Value::as_array)
        .filter(|ratings| !ratings.is_empty())
    {
        let rendered: Vec<String> = ratings
            .iter()
            .filter_map(|rating| {
                let category = field(rating.get("category").and_then(Value::as_str)?);
                Some(match rating.get("probability").and_then(Value::as_str) {
                    Some(probability) if !probability.is_empty() => {
                        format!("{category} ({})", field(probability))
                    }
                    _ => category,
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
pub fn map_stop_reason(reason: &str) -> Result<crate::types::content::StopReason, String> {
    stop_reason(reason).map_err(|other| format!("Unhandled stop reason: {other}"))
}

fn stop_reason(reason: &str) -> Result<crate::types::content::StopReason, &str> {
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
        other => Err(other),
    }
}

/// pi's `buildParams` — identical between `google-generative-ai.ts` and
/// `google-vertex.ts` at the pin: the `GenerateContentParameters` the
/// `onPayload` hook sees.
///
/// The collapsed system message supplies both the current instruction and
/// the active tool declarations.
///
/// # Errors
/// Strict tool or thinking-level errors take precedence over an aborted signal.
pub fn build_params(
    model: &Model,
    context: &TranscriptContext,
    options: &crate::options::StreamOptions,
    tool_choice: Option<&str>,
    thinking: Option<&GoogleThinking>,
) -> Result<Map<String, Value>, String> {
    let collapsed = collapse_system_messages(context);
    let messages = collapsed.messages();
    let contents = convert_collapsed_messages(model, messages);
    let initial_system = get_initial_system_message(messages);
    let current_tools = initial_system
        .and_then(|system| system.tools_added.as_deref())
        .unwrap_or_default();

    let mut generation = Map::new();
    if let Some(temperature) = options.temperature {
        generation.insert("temperature".into(), Value::from(temperature));
    }
    if let Some(max_tokens) = options.max_tokens {
        generation.insert("maxOutputTokens".into(), Value::from(max_tokens));
    }

    let supports_strict_mode = supports_google_strict_tool_sampling(model);
    let converted_tools = convert_tools_with_strict(current_tools, false, supports_strict_mode)?;
    let function_calling_mode = converted_tools
        .as_ref()
        .and_then(|(_, use_strict)| function_calling_mode(tool_choice, *use_strict));
    let system_instruction = initial_system.map_or_default(crate::text::get_system_message_text);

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
    if let Some((tools, _)) = converted_tools {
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
                Value::Object(disabled_google_thinking_config(model)?),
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

/// Assemble the streaming endpoint.
///
/// The SDK passes the path through `new URL(path, base)`, whose WHATWG
/// serialization percent-encodes a non-ASCII custom model id as uppercase
/// UTF-8 bytes.
#[must_use]
pub fn stream_generate_content_url(url_base: &str, model_path: &str) -> String {
    let raw = format!(
        "{}/{}:streamGenerateContent?alt=sse",
        url_base.trim_end_matches('/'),
        model_path
    );
    url::Url::parse(&raw).map_or(raw, Into::into)
}

/// Shared request headers for Gemini Developer API and Vertex AI:
/// client identity → `model.headers` → `base.headers`, plus `content-type`
/// and optional `x-goog-api-key` (yielding to a caller-set key header).
#[must_use]
pub(crate) fn base_request_headers(
    model: &Model,
    base: &crate::options::StreamOptions,
    api_key: Option<&str>,
) -> Map<String, Value> {
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in crate::identity::get_identity_headers(
        &target,
        base.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    ) {
        identity.insert(name, Value::from(value));
    }
    let mut merged = crate::http::headers::provider_headers_to_record(&[
        Some(&identity),
        model.headers.as_ref(),
        base.headers.as_ref(),
    ])
    .unwrap_or_default();
    merged.insert("content-type".into(), Value::from("application/json"));
    if let Some(key) = api_key
        && !key.is_empty()
        && !merged
            .keys()
            .any(|name| name.eq_ignore_ascii_case("x-goog-api-key"))
    {
        merged.insert("x-goog-api-key".into(), Value::from(key));
    }
    merged
}

/// The fields both Google adapters produce from `SimpleStreamOptions`.
pub(crate) struct ResolvedGoogleSimpleOptions {
    pub base: crate::options::StreamOptions,
    pub tool_choice: Option<String>,
    pub thinking: Option<GoogleThinking>,
}

/// Resolve `streamSimple` options for `google-generative-ai` and
/// `google-vertex`: the clamped level becomes a `thinkingLevel` or a
/// `thinkingBudget`, or thinking is disabled.
///
/// # Errors
/// Upstream's unsupported thinking-level mapping error.
pub(crate) fn resolve_simple_options(
    model: &Model,
    context: &TranscriptContext,
    options: &crate::options::SimpleStreamOptions,
) -> Result<ResolvedGoogleSimpleOptions, String> {
    let base = crate::options::build_base_options(model, context, Some(options), None);
    let tool_choice = options.tool_choice.as_ref().map(|choice| {
        match choice {
            crate::types::tool::ToolChoice::Auto => "auto",
            crate::types::tool::ToolChoice::None => "none",
        }
        .to_owned()
    });
    let disabled = || GoogleThinking {
        enabled: false,
        budget_tokens: None,
        level: None,
    };
    let Some(reasoning) = options.reasoning else {
        return Ok(ResolvedGoogleSimpleOptions {
            base,
            tool_choice,
            thinking: Some(disabled()),
        });
    };
    let clamped = crate::cost::clamp_thinking_level(model, reasoning.into());
    let Some(level) = clamped.thinking() else {
        return Ok(ResolvedGoogleSimpleOptions {
            base,
            tool_choice,
            thinking: Some(disabled()),
        });
    };
    let resolved = resolve_google_thinking_level(model, level)?;
    let thinking = if uses_google_thinking_level(model) {
        GoogleThinking {
            enabled: true,
            budget_tokens: None,
            level: Some(to_google_thinking_level(resolved)),
        }
    } else {
        GoogleThinking {
            enabled: true,
            budget_tokens: Some(get_google_budget(
                model,
                resolved,
                options.thinking_budgets.as_ref(),
            )),
            level: None,
        }
    };
    Ok(ResolvedGoogleSimpleOptions {
        base,
        tool_choice,
        thinking: Some(thinking),
    })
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

/// The `@google/genai` SDK wire transformation.
///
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

    /// The API mode whose schema supports a field the other mode rejects.
    #[derive(Clone, Copy)]
    enum SupportedMode {
        /// Gemini Developer API (Mldev).
        Mldev,
        /// Gemini Enterprise Agent Platform (Vertex).
        Vertex,
    }

    impl SupportedMode {
        fn error(self, key: &str) -> String {
            let (supported, rejected) = match self {
                Self::Mldev => ("Gemini Developer API", "Gemini Enterprise Agent Platform"),
                Self::Vertex => ("Gemini Enterprise Agent Platform", "Gemini Developer API"),
            };
            format!(
                "{key} parameter is only supported in {supported} mode, not in {rejected} mode."
            )
        }
    }

    type Converter = fn(&Value) -> Result<Value, String>;

    /// What one ordered table entry does when the input field is present.
    enum FieldAction {
        /// Copy the value unchanged.
        Copy,
        /// Reject the field by presence, even when its value is null.
        Reject(SupportedMode),
        /// Convert one nested object.
        Nested(Converter),
        /// Convert array elements one by one; a non-array copies unchanged,
        /// matching the SDK's `Array.isArray` guard.
        NestedList(Converter),
    }

    /// One entry in an SDK converter's ordered field table.
    struct FieldRule {
        key: &'static str,
        action: FieldAction,
    }

    const fn copy(key: &'static str) -> FieldRule {
        FieldRule {
            key,
            action: FieldAction::Copy,
        }
    }

    const fn reject(key: &'static str, supported: SupportedMode) -> FieldRule {
        FieldRule {
            key,
            action: FieldAction::Reject(supported),
        }
    }

    const fn nested(key: &'static str, converter: Converter) -> FieldRule {
        FieldRule {
            key,
            action: FieldAction::Nested(converter),
        }
    }

    const fn nested_list(key: &'static str, converter: Converter) -> FieldRule {
        FieldRule {
            key,
            action: FieldAction::NestedList(converter),
        }
    }

    /// Check one rejection rule. The result is `true` when the rule is a
    /// rejection (present or absent), so the walker does not look for a value.
    fn rejection_walked(
        object: Option<&Map<String, Value>>,
        rule: &FieldRule,
    ) -> Result<bool, String> {
        let FieldAction::Reject(supported) = rule.action else {
            return Ok(false);
        };
        if object.is_some_and(|map| map.contains_key(rule.key)) {
            return Err(supported.error(rule.key));
        }
        Ok(true)
    }

    /// Convert array elements one by one; a non-array copies unchanged,
    /// matching the SDK's `Array.isArray` guard.
    fn convert_nested_list(value: &Value, converter: Converter) -> Result<Value, String> {
        let Some(items) = value.as_array() else {
            return Ok(value.clone());
        };
        let mut converted = Vec::with_capacity(items.len());
        for item in items {
            converted.push(converter(item)?);
        }
        Ok(Value::Array(converted))
    }

    /// The one ordered-table walker used by the content, part, function and
    /// tool-config converters. Copied and nested fields use the SDK's
    /// `!= null` test, so JSON null is skipped; rejected fields use its
    /// `!== undefined` test, so even a present null errors. Unknown fields
    /// are dropped. A non-object input has no readable properties and
    /// converts to an empty object, as `getValueByPath` does.
    fn convert_ordered(input: &Value, rules: &[FieldRule]) -> Result<Value, String> {
        let object = input.as_object();
        let mut out = Map::new();
        for rule in rules {
            if rejection_walked(object, rule)? {
                continue;
            }
            let Some(value) = object.and_then(|map| map.get(rule.key)) else {
                continue;
            };
            if value.is_null() {
                continue;
            }
            let transformed = match rule.action {
                FieldAction::Nested(converter) => converter(value)?,
                FieldAction::NestedList(converter) => convert_nested_list(value, converter)?,
                // Rejections are walked before the value lookup above.
                FieldAction::Copy | FieldAction::Reject(_) => value.clone(),
            };
            out.insert(rule.key.into(), transformed);
        }
        Ok(Value::Object(out))
    }

    /// `partToMldev` in exact converter order.
    const PART_MLDEV_FIELDS: &[FieldRule] = &[
        copy("mediaResolution"),
        copy("toolCall"),
        copy("toolResponse"),
        copy("audioTranscription"),
        copy("codeExecutionResult"),
        copy("executableCode"),
        copy("fileData"),
        nested("functionCall", transform_function_call_mldev),
        copy("functionResponse"),
        copy("inlineData"),
        copy("text"),
        copy("thought"),
        copy("thoughtSignature"),
        copy("videoMetadata"),
        copy("partMetadata"),
        copy("mediaProcessing"),
        copy("speechMetadata"),
        copy("documentMetadata"),
        copy("spreadsheetMetadata"),
        copy("audioMetadata"),
    ];

    /// `partToVertex` in exact converter order. Vertex has no
    /// `functionCallToVertex`; it copies the object unchanged.
    const PART_VERTEX_FIELDS: &[FieldRule] = &[
        copy("mediaResolution"),
        reject("toolCall", SupportedMode::Mldev),
        reject("toolResponse", SupportedMode::Mldev),
        copy("audioTranscription"),
        copy("codeExecutionResult"),
        copy("executableCode"),
        copy("fileData"),
        copy("functionCall"),
        nested("functionResponse", transform_function_response_vertex),
        copy("inlineData"),
        copy("text"),
        copy("thought"),
        copy("thoughtSignature"),
        copy("videoMetadata"),
        reject("partMetadata", SupportedMode::Mldev),
        copy("mediaProcessing"),
        copy("speechMetadata"),
        copy("documentMetadata"),
        copy("spreadsheetMetadata"),
        copy("audioMetadata"),
    ];

    /// `functionCallToMldev` in exact converter order.
    const FUNCTION_CALL_MLDEV_FIELDS: &[FieldRule] = &[
        copy("args"),
        copy("id"),
        copy("name"),
        reject("partialArgs", SupportedMode::Vertex),
        reject("willContinue", SupportedMode::Vertex),
    ];

    /// `functionCallingConfigToMldev` in exact converter order. Vertex
    /// copies this object unchanged inside `toolConfig`.
    const FUNCTION_CALLING_CONFIG_MLDEV_FIELDS: &[FieldRule] = &[
        copy("allowedFunctionNames"),
        copy("mode"),
        reject("streamFunctionCallArguments", SupportedMode::Vertex),
    ];

    /// `functionResponseToVertex` in exact converter order. Mldev copies
    /// function responses unchanged inside a part.
    const FUNCTION_RESPONSE_VERTEX_FIELDS: &[FieldRule] = &[
        copy("id"),
        copy("name"),
        nested_list("parts", transform_function_response_part_vertex),
        copy("response"),
        copy("scheduling"),
        reject("willContinue", SupportedMode::Mldev),
    ];

    /// `functionResponsePartToVertex` in exact converter order. Mldev
    /// copies these parts unchanged inside the copied function response.
    const FUNCTION_RESPONSE_PART_VERTEX_FIELDS: &[FieldRule] = &[
        copy("fileData"),
        copy("inlineData"),
        reject("mediaProcessing", SupportedMode::Mldev),
        copy("mediaResolution"),
        copy("videoMetadata"),
        copy("documentMetadata"),
        copy("spreadsheetMetadata"),
        copy("audioMetadata"),
    ];

    /// `contentToMldev`/`contentToVertex`: converted `parts`, then `role`.
    const CONTENT_MLDEV_FIELDS: &[FieldRule] =
        &[nested_list("parts", transform_part_mldev), copy("role")];
    const CONTENT_VERTEX_FIELDS: &[FieldRule] =
        &[nested_list("parts", transform_part_vertex), copy("role")];

    /// `toolConfigToMldev` in exact converter order.
    const TOOL_CONFIG_MLDEV_FIELDS: &[FieldRule] = &[
        nested(
            "functionCallingConfig",
            transform_function_calling_config_mldev,
        ),
        copy("retrievalConfig"),
        copy("includeServerSideToolInvocations"),
    ];

    /// `toolConfigToVertex` in exact converter order.
    const TOOL_CONFIG_VERTEX_FIELDS: &[FieldRule] = &[
        copy("functionCallingConfig"),
        copy("retrievalConfig"),
        reject("includeServerSideToolInvocations", SupportedMode::Mldev),
    ];

    fn transform_part_mldev(part: &Value) -> Result<Value, String> {
        convert_ordered(part, PART_MLDEV_FIELDS)
    }

    fn transform_part_vertex(part: &Value) -> Result<Value, String> {
        convert_ordered(part, PART_VERTEX_FIELDS)
    }

    fn transform_function_call_mldev(call: &Value) -> Result<Value, String> {
        convert_ordered(call, FUNCTION_CALL_MLDEV_FIELDS)
    }

    fn transform_function_calling_config_mldev(calling: &Value) -> Result<Value, String> {
        convert_ordered(calling, FUNCTION_CALLING_CONFIG_MLDEV_FIELDS)
    }

    fn transform_function_response_vertex(response: &Value) -> Result<Value, String> {
        convert_ordered(response, FUNCTION_RESPONSE_VERTEX_FIELDS)
    }

    fn transform_function_response_part_vertex(part: &Value) -> Result<Value, String> {
        convert_ordered(part, FUNCTION_RESPONSE_PART_VERTEX_FIELDS)
    }

    /// `contentToMldev`/`contentToVertex` for one content object.
    fn transform_content(content: &Value, variant: Variant) -> Result<Value, String> {
        match variant {
            Variant::Mldev => convert_ordered(content, CONTENT_MLDEV_FIELDS),
            Variant::Vertex => convert_ordered(content, CONTENT_VERTEX_FIELDS),
        }
    }

    /// `toolConfigToMldev`/`toolConfigToVertex`.
    fn transform_tool_config(config: &Value, variant: Variant) -> Result<Value, String> {
        match variant {
            Variant::Mldev => convert_ordered(config, TOOL_CONFIG_MLDEV_FIELDS),
            Variant::Vertex => convert_ordered(config, TOOL_CONFIG_VERTEX_FIELDS),
        }
    }

    /// `_isContent`: an object whose `parts` property is an array.
    fn is_content(value: &Value) -> bool {
        value
            .as_object()
            .and_then(|map| map.get("parts"))
            .is_some_and(Value::is_array)
    }

    /// `_isFunctionCallPart` / `_isFunctionResponsePart`: mere key presence
    /// counts, even when the value is null.
    fn is_function_part(value: &Value) -> bool {
        value.as_object().is_some_and(|map| {
            map.contains_key("functionCall") || map.contains_key("functionResponse")
        })
    }

    /// JavaScript's `typeof` for the values JSON can carry.
    const fn js_typeof(value: &Value) -> &'static str {
        match value {
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Null | Value::Array(_) | Value::Object(_) => "object",
        }
    }

    /// `tPart`: strings become text parts; objects (including arrays, by
    /// JavaScript `typeof`) pass through.
    fn t_part(value: &Value) -> Result<Value, String> {
        if value.is_null() {
            return Err(String::from("PartUnion is required"));
        }
        match value {
            Value::String(text) => Ok(Value::Object(Map::from_iter([(
                String::from("text"),
                Value::from(text.clone()),
            )]))),
            Value::Array(_) | Value::Object(_) => Ok(value.clone()),
            _ => Err(format!("Unsupported part type: {}", js_typeof(value))),
        }
    }

    /// `tParts`: a non-array is one part; array entries are normalized one
    /// by one. Empty and null inputs are errors.
    fn t_parts(value: &Value) -> Result<Vec<Value>, String> {
        if value.is_null() || value.as_array().is_some_and(Vec::is_empty) {
            return Err(String::from("PartListUnion is required"));
        }
        if let Some(values) = value.as_array() {
            let mut parts = Vec::with_capacity(values.len());
            for item in values {
                parts.push(t_part(item)?);
            }
            return Ok(parts);
        }
        Ok(vec![t_part(value)?])
    }

    /// `tContent`: an existing content object passes through; every other
    /// `PartUnion` becomes user content with normalized parts.
    fn t_content(value: &Value) -> Result<Value, String> {
        if value.is_null() {
            return Err(String::from("ContentUnion is required"));
        }
        if is_content(value) {
            return Ok(value.clone());
        }
        let mut content = Map::new();
        content.insert("role".into(), Value::from("user"));
        content.insert("parts".into(), Value::from(t_parts(value)?));
        Ok(Value::Object(content))
    }

    /// `tContents`: strings and bare parts normalize into one user content;
    /// an array must be uniformly contents or bare parts, and bare function
    /// parts must be wrapped explicitly.
    fn t_contents(value: &Value) -> Result<Vec<Value>, String> {
        if value.is_null() || value.as_array().is_some_and(Vec::is_empty) {
            return Err(String::from("contents are required"));
        }
        if !value.is_array() {
            if is_function_part(value) {
                return Err(String::from(
                    "To specify functionCall or functionResponse parts, please wrap them in a Content object, specifying the role for them",
                ));
            }
            return Ok(vec![t_content(value)?]);
        }
        let Some(items) = value.as_array() else {
            return Err(String::from("contents are required"));
        };
        let is_content_array = items.first().is_some_and(is_content);
        let mut result = Vec::new();
        let mut accumulated_parts = Vec::new();
        for item in items {
            if is_content(item) != is_content_array {
                return Err(String::from(
                    "Mixing Content and Parts is not supported, please group the parts into a the appropriate Content objects and specify the roles for them",
                ));
            }
            if is_content(item) {
                result.push(item.clone());
            } else if is_function_part(item) {
                return Err(String::from(
                    "To specify functionCall or functionResponse parts, please wrap them, and any other parts, in Content objects as appropriate, specifying the role for them",
                ));
            } else {
                accumulated_parts.push(item.clone());
            }
        }
        if !is_content_array {
            let parts = t_parts(&Value::Array(accumulated_parts))?;
            let mut content = Map::new();
            content.insert("role".into(), Value::from("user"));
            content.insert("parts".into(), Value::from(parts));
            result.push(Value::Object(content));
        }
        Ok(result)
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
        // The converter's field order; destinations per variant where they
        // differ.
        let fields: [(&str, Dest); 35] = [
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
            ("generationOutputConfig", Dest::Root),
            ("store", Dest::Root),
        ];
        for (key, dest) in fields {
            // Variant-specific forbidden fields error even on `undefined`;
            // our values cannot be `undefined`, presence is the check.
            match (key, variant) {
                (
                    "routingConfig"
                    | "modelSelectionConfig"
                    | "audioTimestamp"
                    | "modelArmorConfig"
                    | "generationOutputConfig",
                    Variant::Mldev,
                ) if map.contains_key(key) => {
                    return Err(SupportedMode::Vertex.error(key));
                }
                ("enableEnhancedCivicAnswers" | "store", Variant::Vertex)
                    if map.contains_key(key) =>
                {
                    return Err(SupportedMode::Mldev.error(key));
                }
                _ => {}
            }
            let Some(value) = map.get(key) else { continue };
            // Ordinary converter fields test `!= null`: JSON null is skipped,
            // while the forbidden fields above still error by presence.
            if value.is_null() {
                continue;
            }
            let value = match key {
                "systemInstruction" => transform_content(&t_content(value)?, variant)?,
                "toolConfig" => transform_tool_config(value, variant)?,
                _ => value.clone(),
            };
            let output_key = match (key, variant) {
                ("modelSelectionConfig", Variant::Vertex) => "modelConfig",
                ("generationOutputConfig", Variant::Vertex) => "outputConfig",
                _ => key,
            };
            match dest {
                Dest::Root => {
                    body.insert(output_key.into(), value);
                }
                Dest::Gen => {
                    generation.insert(output_key.into(), value);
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
        if let Some(contents) = params.get("contents").filter(|value| !value.is_null()) {
            let normalized = t_contents(contents)?;
            let mut transformed = Vec::with_capacity(normalized.len());
            for content in &normalized {
                transformed.push(transform_content(content, variant)?);
            }
            body.insert("contents".into(), Value::from(transformed));
        }
        if let Some(config) = params.get("config").filter(|value| !value.is_null()) {
            let generation = transform_config(config, &mut body, variant)?;
            body.insert("generationConfig".into(), Value::Object(generation));
        }
        let bytes = crate::json::to_vec(&Value::Object(body)).map_err(|error| error.to_string())?;
        Ok(Transformed {
            model_path,
            body: bytes,
        })
    }

    #[cfg(test)]
    #[expect(
        clippy::panic,
        clippy::indexing_slicing,
        reason = "test code asserts freely"
    )]
    mod tests {
        use serde_json::{Map, json};

        use super::{Transformed, Variant, transform};

        fn object_one(key: &str, value: serde_json::Value) -> serde_json::Value {
            serde_json::Value::Object(Map::from_iter([(String::from(key), value)]))
        }

        fn body(params: &serde_json::Value, variant: Variant) -> serde_json::Value {
            let Transformed { body, .. } =
                transform(params, variant).unwrap_or_else(|error| panic!("transform: {error}"));
            serde_json::from_slice(&body).unwrap_or_else(|error| panic!("body json: {error}"))
        }

        fn transform_error(params: &serde_json::Value, variant: Variant) -> String {
            transform(params, variant)
                .err()
                .unwrap_or_else(|| panic!("expected a transform error"))
        }

        fn part_contents(part: &serde_json::Value) -> serde_json::Value {
            json!({
                "model": "gemini-2.5-flash",
                "contents": [{ "role": "user", "parts": [part] }],
            })
        }

        /// Every copied part field appears in the SDK converter order and
        /// unknown keys are dropped.
        #[test]
        fn part_tables_cover_every_field_in_order() {
            let all = [
                "mediaResolution",
                "toolCall",
                "toolResponse",
                "audioTranscription",
                "codeExecutionResult",
                "executableCode",
                "fileData",
                "functionCall",
                "functionResponse",
                "inlineData",
                "text",
                "thought",
                "thoughtSignature",
                "videoMetadata",
                "partMetadata",
                "mediaProcessing",
                "speechMetadata",
                "documentMetadata",
                "spreadsheetMetadata",
                "audioMetadata",
            ];
            for (variant, rejected) in [
                (Variant::Mldev, &[][..]),
                (
                    Variant::Vertex,
                    &["toolCall", "toolResponse", "partMetadata"][..],
                ),
            ] {
                let mut part = Map::new();
                part.insert("unknown".into(), json!(true));
                part.extend(
                    all.iter()
                        .rev()
                        .filter(|key| !rejected.contains(*key))
                        .map(|key| (String::from(*key), json!(true))),
                );
                let value = body(&part_contents(&json!(part)), variant);
                let object = value["contents"][0]["parts"][0]
                    .as_object()
                    .unwrap_or_else(|| panic!("part object"));
                let expected: Vec<&str> = all
                    .iter()
                    .copied()
                    .filter(|key| !rejected.contains(key))
                    .collect();
                let actual: Vec<&str> = object.keys().map(String::as_str).collect();
                assert_eq!(actual, expected);
                assert!(!object.contains_key("unknown"));
            }
        }

        /// Vertex part rejections fire when the forbidden key is present,
        /// even as null.
        #[test]
        fn vertex_part_rejections_fire_on_null() {
            for key in ["toolCall", "toolResponse", "partMetadata"] {
                let error = transform_error(
                    &part_contents(&object_one(key, serde_json::Value::Null)),
                    Variant::Vertex,
                );
                assert_eq!(
                    error,
                    format!(
                        "{key} parameter is only supported in Gemini Developer API mode, not in Gemini Enterprise Agent Platform mode."
                    )
                );
            }
        }

        /// Nested function tables keep the SDK's null-rejection semantics.
        #[test]
        fn nested_function_rejections_fire_on_null() {
            for key in ["partialArgs", "willContinue"] {
                let error = transform_error(
                    &part_contents(&json!({
                        "functionCall": { "name": "lookup", key: null }
                    })),
                    Variant::Mldev,
                );
                assert_eq!(
                    error,
                    format!(
                        "{key} parameter is only supported in Gemini Enterprise Agent Platform mode, not in Gemini Developer API mode."
                    )
                );
            }

            let stream_arguments_error = transform_error(
                &json!({
                    "model": "gemini-2.5-flash",
                    "contents": "hi",
                    "config": {
                        "toolConfig": {
                            "functionCallingConfig": {
                                "streamFunctionCallArguments": null
                            }
                        }
                    }
                }),
                Variant::Mldev,
            );
            assert_eq!(
                stream_arguments_error,
                "streamFunctionCallArguments parameter is only supported in Gemini Enterprise Agent Platform mode, not in Gemini Developer API mode."
            );

            let response_continue_error = transform_error(
                &part_contents(&json!({
                    "functionResponse": { "name": "lookup", "willContinue": null }
                })),
                Variant::Vertex,
            );
            assert_eq!(
                response_continue_error,
                "willContinue parameter is only supported in Gemini Developer API mode, not in Gemini Enterprise Agent Platform mode."
            );

            let media_processing_error = transform_error(
                &part_contents(&json!({
                    "functionResponse": {
                        "name": "lookup",
                        "parts": [{ "mediaProcessing": null }]
                    }
                })),
                Variant::Vertex,
            );
            assert_eq!(
                media_processing_error,
                "mediaProcessing parameter is only supported in Gemini Developer API mode, not in Gemini Enterprise Agent Platform mode."
            );
        }

        /// `toolConfig` uses the converter tables in Mldev and copies the
        /// calling config unchanged in Vertex; tools stay byte-for-byte the
        /// hook-supplied nested configuration in both variants.
        #[test]
        fn tool_config_and_tools_follow_their_variant_tables() {
            let tools = json!([{ "customTool": { "nested": null, "unknown": [1, 2] } }]);
            let mldev = body(
                &json!({
                    "model": "gemini-2.5-flash",
                    "contents": "hi",
                    "config": {
                        "tools": tools,
                        "toolConfig": {
                            "includeServerSideToolInvocations": true,
                            "retrievalConfig": { "mode": "dynamic" },
                            "functionCallingConfig": {
                                "mode": "AUTO",
                                "allowedFunctionNames": ["lookup"]
                            }
                        }
                    }
                }),
                Variant::Mldev,
            );
            assert_eq!(mldev["tools"], tools);
            let tool_config = mldev["toolConfig"]
                .as_object()
                .unwrap_or_else(|| panic!("toolConfig"));
            let keys: Vec<&str> = tool_config.keys().map(String::as_str).collect();
            assert_eq!(
                keys,
                [
                    "functionCallingConfig",
                    "retrievalConfig",
                    "includeServerSideToolInvocations"
                ]
            );
            let calling = mldev["toolConfig"]["functionCallingConfig"]
                .as_object()
                .unwrap_or_else(|| panic!("functionCallingConfig"));
            let calling_keys: Vec<&str> = calling.keys().map(String::as_str).collect();
            assert_eq!(calling_keys, ["allowedFunctionNames", "mode"]);

            let calling_with_null = json!({
                "streamFunctionCallArguments": null,
                "mode": "AUTO"
            });
            let vertex = body(
                &json!({
                    "model": "gemini-2.5-flash",
                    "contents": "hi",
                    "config": {
                        "tools": tools,
                        "toolConfig": {
                            "functionCallingConfig": calling_with_null,
                            "retrievalConfig": { "mode": "dynamic" }
                        }
                    }
                }),
                Variant::Vertex,
            );
            assert_eq!(vertex["tools"], tools);
            assert_eq!(
                vertex["toolConfig"]["functionCallingConfig"],
                calling_with_null
            );
        }

        /// Top-level variant renames and null rejections match the SDK's
        /// generation-config converter.
        #[test]
        fn generation_config_variant_fields_rename_or_reject_on_null() {
            let vertex = body(
                &json!({
                    "model": "gemini-2.5-flash",
                    "contents": "hi",
                    "config": {
                        "routingConfig": { "route": 1 },
                        "modelSelectionConfig": { "model": 2 },
                        "audioTimestamp": true,
                        "generationOutputConfig": { "output": 3 }
                    }
                }),
                Variant::Vertex,
            );
            assert_eq!(
                vertex["generationConfig"]["routingConfig"],
                json!({ "route": 1 })
            );
            assert_eq!(
                vertex["generationConfig"]["modelConfig"],
                json!({ "model": 2 })
            );
            assert_eq!(vertex["generationConfig"]["audioTimestamp"], json!(true));
            assert_eq!(vertex["outputConfig"], json!({ "output": 3 }));
            assert!(
                !vertex["generationConfig"]
                    .as_object()
                    .is_some_and(|config| { config.contains_key("modelSelectionConfig") })
            );

            for key in [
                "routingConfig",
                "modelSelectionConfig",
                "audioTimestamp",
                "generationOutputConfig",
            ] {
                let error = transform_error(
                    &json!({
                        "model": "gemini-2.5-flash",
                        "contents": "hi",
                        "config": { key: null }
                    }),
                    Variant::Mldev,
                );
                assert_eq!(
                    error,
                    format!(
                        "{key} parameter is only supported in Gemini Enterprise Agent Platform mode, not in Gemini Developer API mode."
                    )
                );
            }
            for key in ["enableEnhancedCivicAnswers", "store"] {
                let error = transform_error(
                    &json!({
                        "model": "gemini-2.5-flash",
                        "contents": "hi",
                        "config": { key: null }
                    }),
                    Variant::Vertex,
                );
                assert_eq!(
                    error,
                    format!(
                        "{key} parameter is only supported in Gemini Developer API mode, not in Gemini Enterprise Agent Platform mode."
                    )
                );
            }
        }
    }
}

/// The streaming fold both google adapters share: upstream duplicates the
/// loop in `google-generative-ai.ts` and `google-vertex.ts` modulo the
/// provider label in error strings. `send_and_fold` sends one prepared
/// request and folds the SSE stream into `sender`.
#[cfg(feature = "http")]
pub(crate) mod stream {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bytes::Buf as _;
    use bytes::Bytes;
    use futures::StreamExt;
    use serde_json::Value;
    use tokio_util::sync::CancellationToken;

    use super::{is_thinking_part, prompt_block_error, stop_reason, wire};
    use crate::api::stream_support::{
        ScopedPost, closed, header_pairs, post_provider_json, publish_provider_event,
        publish_response,
    };
    use crate::cost::calculate_cost;
    use crate::http::client::{
        HttpClient, ProviderPostOutcome, ProviderProtocol, ProviderSdkBody, ProviderSdkError,
        StatuslessKind,
    };
    use crate::options::StreamOptions;
    use crate::stream::publication::{CredentialPublication, ProviderFailure, TerminalDiagnostic};
    use crate::stream::{AssistantStreamSender, DoneReason, Metadata};
    use crate::types::content::{
        AssistantContentBlock, StopReason, TextContent, ThinkingContent, ToolCall,
    };
    use crate::types::model::Model;
    use crate::types::usage::Usage;

    /// The `@google/genai` response-side conversion
    /// (`generateContentResponseFromMldev`/`generateContentResponseFromVertex`
    /// with `candidateFromMldev`): the chunk object is rebuilt in the
    /// converter's key order and unknown keys are dropped. `content` (and
    /// vertex candidates wholesale) pass through by identity; mldev
    /// `citationMetadata` renames `citationSources` to `citations`.
    fn convert_response(chunk: &Value, variant: wire::Variant) -> Value {
        use serde_json::Map;
        let Some(object) = chunk.as_object() else {
            return chunk.clone();
        };
        let mut out = Map::new();
        if let Some(value) = object.get("sdkHttpResponse") {
            out.insert("sdkHttpResponse".into(), value.clone());
        }
        if let Some(candidates) = object.get("candidates") {
            let converted = match (variant, candidates) {
                (wire::Variant::Mldev, Value::Array(items)) => {
                    Value::Array(items.iter().map(convert_candidate_mldev).collect())
                }
                _ => candidates.clone(),
            };
            out.insert("candidates".into(), converted);
        }
        let tail: &[&str] = match variant {
            wire::Variant::Mldev => &[
                "modelVersion",
                "promptFeedback",
                "responseId",
                "usageMetadata",
                "modelStatus",
            ],
            wire::Variant::Vertex => &[
                "createTime",
                "modelVersion",
                "promptFeedback",
                "responseId",
                "usageMetadata",
            ],
        };
        for key in tail {
            if let Some(value) = object.get(*key) {
                out.insert((*key).into(), value.clone());
            }
        }
        Value::Object(out)
    }

    /// `candidateFromMldev`: fixed key order, unknown keys dropped, `content`
    /// by identity, `citationMetadata` with `citationSources` renamed to
    /// `citations`.
    fn convert_candidate_mldev(candidate: &Value) -> Value {
        use serde_json::Map;
        let Some(object) = candidate.as_object() else {
            return candidate.clone();
        };
        let mut out = Map::new();
        if let Some(content) = object.get("content") {
            out.insert("content".into(), content.clone());
        }
        if let Some(citations) = object.get("citationMetadata") {
            let renamed = citations
                .as_object()
                .and_then(|meta| meta.get("citationSources"))
                .map_or(Value::Object(Map::new()), |sources| {
                    let mut citation = Map::new();
                    citation.insert("citations".into(), sources.clone());
                    Value::Object(citation)
                });
            out.insert("citationMetadata".into(), renamed);
        }
        for key in [
            "tokenCount",
            "finishReason",
            "groundingMetadata",
            "avgLogprobs",
            "index",
            "logprobsResult",
            "safetyRatings",
            "urlContextMetadata",
            "continuationToken",
        ] {
            if let Some(value) = object.get(key) {
                out.insert(key.into(), value.clone());
            }
        }
        Value::Object(out)
    }

    /// One prepared request: URL, headers and body bytes.
    pub(crate) struct PreparedRequest<'a> {
        pub url: &'a str,
        pub headers: &'a serde_json::Map<String, Value>,
        pub body: Vec<u8>,
    }

    /// The fold's inputs beyond the wire: pi-shaped model/options plus
    /// the API flavour. `label` is the provider label of upstream's error
    /// strings (`"Google"` / `"Google Vertex"`).
    pub(crate) struct FoldInput<'a> {
        pub model: &'a Model,
        pub base: &'a StreamOptions,
        pub label: &'static str,
        pub variant: wire::Variant,
        pub tool_counter: &'a AtomicU64,
    }

    fn unwrap_google_outcome(
        outcome: ProviderPostOutcome,
        signal: &CancellationToken,
        publication: &CredentialPublication,
    ) -> Result<reqwest::Response, ProviderFailure> {
        match outcome {
            ProviderPostOutcome::Success(response) => Ok(response),
            ProviderPostOutcome::Cancelled => {
                Err(TerminalDiagnostic::fixed("Request aborted").into())
            }
            ProviderPostOutcome::LocalBodyLimit { status, notice } => {
                let message = crate::json::to_string(&serde_json::json!({"error": {
                    "message": notice, "code": status, "status": "",
                }}))
                .map_err(|e| e.to_string())?;
                Err(TerminalDiagnostic::fixed_owned(message).into())
            }
            ProviderPostOutcome::StatuslessFailure(failure) => {
                if signal.is_cancelled() {
                    return Err(TerminalDiagnostic::fixed("Request aborted").into());
                }
                let diagnostic = match failure.kind {
                    StatuslessKind::Unconfirmed(notice) => {
                        let message = crate::json::to_string(&serde_json::json!({"error": {
                            "message": notice, "code": failure.transport_status, "status": "",
                        }}))
                        .map_err(|e| e.to_string())?;
                        TerminalDiagnostic::fixed_owned(message)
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
                Err(sdk_error_diagnostic(error, publication)?.into())
            }
        }
    }

    /// Send the prepared request and process the SSE events; the error
    /// string is the message upstream's `catch` records, with request
    /// authorization values redacted when a server echoes them back.
    pub(crate) async fn send_and_fold(
        http: &Arc<HttpClient>,
        request: PreparedRequest<'_>,
        input: FoldInput<'_>,
        signal: &CancellationToken,
        sender: &mut AssistantStreamSender,
    ) -> Result<DoneReason, ProviderFailure> {
        let PreparedRequest { url, headers, body } = request;
        let FoldInput {
            model,
            base,
            label,
            variant,
            tool_counter,
        } = input;
        let post = http
            .prepare_post(url, &header_pairs(headers))
            .map_err(|error| crate::http::error_body::with_cause_detail(&error))?;
        sender.bind_provider(&post);
        let body_bytes = Bytes::from(body);
        let sent = post_provider_json(
            http,
            ScopedPost {
                url,
                body: &body_bytes,
                post,
                publication: sender.publication(),
                protocol: ProviderProtocol::Google,
            },
            base,
            signal,
            model,
        )
        .await;
        let response = unwrap_google_outcome(sent, signal, sender.publication())?;
        let Some(header_map) = publish_response(sender, base, &response, model, signal).await
        else {
            drop(response);
            return Err(TerminalDiagnostic::fixed("Request aborted").into());
        };
        sender.start().await.map_err(|_| closed())?;

        let mut sdk_http_response = serde_json::Map::new();
        sdk_http_response.insert("headers".into(), Value::Object(header_map));
        let sdk_http_response = Value::Object(sdk_http_response);

        let mut state = StreamState::new(label, tool_counter);
        // The SDK's own segmentation (`processStreamResponse`): records end
        // at the earliest of `\n\n`/`\r\r`/`\r\n\r\n` — ASCII bytes,
        // so scanning raw bytes is safe for split multibyte sequences —
        // non-`data:` segments drop, and EOF with a non-blank remainder is
        // the "Incomplete JSON segment" error.
        let segment_ctx = SegmentContext {
            variant,
            sdk_http_response: &sdk_http_response,
            base,
            model,
            signal,
        };
        let mut records = GoogleRecordBuffer::new();
        let mut bytes_stream = response.bytes_stream();
        loop {
            let next = tokio::select! {
                biased;
                () = signal.cancelled() => {
                    return Err(TerminalDiagnostic::fixed("Request was aborted").into());
                }
                next = bytes_stream.next() => next,
            };
            let Some(next) = next else { break };
            let incoming = next.map_err(|error| error.to_string())?;
            records.push(&incoming);
            drain_segments(&mut records, &segment_ctx, &mut state, sender).await?;
        }
        if records.has_non_whitespace() {
            return Err(TerminalDiagnostic::fixed("Incomplete JSON segment at the end").into());
        }
        if signal.is_cancelled() {
            return Err(TerminalDiagnostic::fixed("Request was aborted").into());
        }
        state.finish(sender).await
    }

    async fn drain_segments(
        records: &mut GoogleRecordBuffer,
        ctx: &SegmentContext<'_>,
        state: &mut StreamState<'_>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), ProviderFailure> {
        while let Some(segment) = records.next_segment()? {
            if ctx.signal.is_cancelled() {
                return Err(TerminalDiagnostic::fixed("Request was aborted").into());
            }
            process_segment(&segment, ctx, state, sender).await?;
        }
        Ok(())
    }

    /// Incremental segmentation of Google's SSE records. `scan_offset`
    /// resumes at most three bytes before the first unexamined byte (the
    /// longest delimiter is four bytes), so delimiter scanning is linear in
    /// input size rather than quadratic for a record that never ends.
    struct GoogleRecordBuffer {
        buffer: bytes::BytesMut,
        scan_offset: usize,
        #[cfg(test)]
        scanned_positions: std::cell::Cell<usize>,
    }

    impl GoogleRecordBuffer {
        fn new() -> Self {
            Self {
                buffer: bytes::BytesMut::new(),
                scan_offset: 0,
                #[cfg(test)]
                scanned_positions: std::cell::Cell::new(0),
            }
        }

        fn push(&mut self, incoming: &[u8]) {
            self.buffer.extend_from_slice(incoming);
        }

        fn has_non_whitespace(&self) -> bool {
            self.buffer.iter().any(|byte| !byte.is_ascii_whitespace())
        }

        /// Pop the next complete record segment, enforcing the shared SSE
        /// event-size ceiling before an unterminated record can grow past it.
        fn next_segment(&mut self) -> Result<Option<Bytes>, String> {
            let limit = crate::http::sse::MAX_SSE_EVENT_BYTES;
            if let Some((index, length)) = self.find_record_delimiter() {
                return self.take_segment(index, length, limit);
            }
            self.no_segment(limit)
        }

        /// Scan only the not-yet-examined delimiter positions, with the
        /// three-byte overlap a cross-chunk four-byte delimiter can need.
        fn find_record_delimiter(&self) -> Option<(usize, usize)> {
            let start = self.scan_offset.min(self.buffer.len());
            let end = self.buffer.len().saturating_sub(1);
            let mut scanned = 0usize;
            let buffer = self.buffer.as_ref();
            let found = (start..end).find_map(|position| {
                scanned = scanned.saturating_add(1);
                record_delimiter_at(buffer, position).map(|length| (position, length))
            });
            #[cfg(test)]
            self.scanned_positions
                .set(self.scanned_positions.get().saturating_add(scanned));
            found
        }

        fn take_segment(
            &mut self,
            index: usize,
            length: usize,
            limit: usize,
        ) -> Result<Option<Bytes>, String> {
            if index > limit {
                return Err(format!("SSE event exceeded the {limit} byte limit"));
            }
            let segment = self.buffer.split_to(index);
            self.buffer.advance(length);
            // Bytes after the delimiter have not been examined yet.
            self.scan_offset = 0;
            Ok(Some(segment.freeze()))
        }

        fn no_segment(&mut self, limit: usize) -> Result<Option<Bytes>, String> {
            // A delimiter starting exactly at the cap can need three bytes
            // beyond it (`\r\n\r\n` is four bytes long). Once `limit + 4`
            // bytes are pending, every delimiter position at or before the
            // cap was complete and scanned; still finding none is overflow.
            if self.buffer.len() > limit + 3 {
                return Err(format!("SSE event exceeded the {limit} byte limit"));
            }
            self.scan_offset = self.buffer.len().saturating_sub(3);
            Ok(None)
        }
    }

    /// The SDK's record delimiters at one byte position
    /// (`['\n\n', '\r\r', '\r\n\r\n']`). No two can start at the same
    /// byte because their first two bytes differ.
    fn record_delimiter_at(buffer: &[u8], index: usize) -> Option<usize> {
        if buffer.get(index..index + 2) == Some(b"\n\n".as_slice())
            || buffer.get(index..index + 2) == Some(b"\r\r".as_slice())
        {
            return Some(2);
        }
        if buffer.get(index..index + 4) == Some(b"\r\n\r\n".as_slice()) {
            return Some(4);
        }
        None
    }

    /// One complete segment of the SDK's stream: non-`data:` segments drop;
    /// error chunks surface through `throwIfStreamErrorChunk`; the parsed
    /// chunk is converted and enriched with `sdkHttpResponse` before the
    /// provider event and the fold see it.
    struct SegmentContext<'a> {
        variant: wire::Variant,
        sdk_http_response: &'a Value,
        base: &'a StreamOptions,
        model: &'a Model,
        signal: &'a CancellationToken,
    }

    fn format_stream_error_status(status: &Value) -> String {
        if status.is_null() {
            String::from("undefined")
        } else {
            crate::json::js_string(status)
        }
    }

    async fn process_segment(
        segment: &[u8],
        ctx: &SegmentContext<'_>,
        state: &mut StreamState<'_>,
        sender: &mut AssistantStreamSender,
    ) -> Result<(), ProviderFailure> {
        let text = String::from_utf8_lossy(segment);
        let trimmed = text.trim();
        if !trimmed.starts_with("data:") {
            return Ok(());
        }
        let data = trimmed[5..].trim();
        let parsed: Value = crate::json::from_str(data).map_err(|error| error.to_string())?;
        if let Some(code) = parsed.pointer("/error/code").and_then(Value::as_f64)
            && (400.0..600.0).contains(&code)
        {
            let status = parsed
                .pointer("/error/status")
                .cloned()
                .unwrap_or(Value::Null);
            let diagnostic =
                sender
                    .publication()
                    .json_diagnostic([parsed, status], |[value, status]| {
                        Ok(format!(
                            "got status: {}. {}",
                            format_stream_error_status(status),
                            crate::json::to_string(value)?
                        ))
                    })?;
            return Err(diagnostic.into());
        }
        let mut converted = convert_response(&parsed, ctx.variant);
        if let Some(object) = converted.as_object_mut() {
            object.insert("sdkHttpResponse".into(), ctx.sdk_http_response.clone());
        }
        if !publish_provider_event(sender, ctx.base, &converted, ctx.model, ctx.signal).await {
            return Err(TerminalDiagnostic::fixed("Request was aborted").into());
        }
        state.apply(&converted, ctx.model, sender).await
    }

    /// `throwErrorIfNotOK` + `formatProviderError(normalizeProviderError(...))`.
    fn sdk_error_diagnostic(
        error: Box<ProviderSdkError>,
        publication: &CredentialPublication,
    ) -> Result<TerminalDiagnostic, String> {
        use secrecy::ExposeSecret as _;
        match error.body {
            ProviderSdkBody::GoogleJson(parsed) => publication
                .json_diagnostic([parsed.into_inner()], |[value]| {
                    crate::json::to_string(value)
                }),
            ProviderSdkBody::GoogleText { body, status_text } => publication.json_diagnostic(
                [
                    Value::from(body.expose_secret()),
                    Value::from(status_text.expose_secret()),
                ],
                |[message, status]| {
                    crate::json::to_string(&serde_json::json!({"error": {
                        "message": message, "code": error.status, "status": status,
                    }}))
                },
            ),
            ProviderSdkBody::AnthropicText(_) | ProviderSdkBody::AnthropicTransport(_) => Err(
                String::from("unexpected Anthropic error payload in Google adapter"),
            ),
        }
    }

    /// The fold state upstream keeps on `output` plus the open block.
    struct StreamState<'a> {
        current: Option<OpenBlock>,
        tool_counter: &'a AtomicU64,
        tool_ids: Vec<String>,
        saw_tool_call: bool,
        stop_reason: StopReason,
        raw_stop_reason: Option<String>,
        prompt_block_error: Option<TerminalDiagnostic>,
        response_id_seen: bool,
        chunks: u64,
        label: &'static str,
    }

    enum OpenBlock {
        Text(usize, TextContent),
        Thinking(usize, ThinkingContent),
    }

    #[expect(
        clippy::excessive_nesting,
        reason = "byte-parity port of upstream's stream fold; its branch depth mirrors the reference implementation so each divergence review maps one-to-one"
    )]
    impl<'a> StreamState<'a> {
        const fn new(label: &'static str, tool_counter: &'a AtomicU64) -> Self {
            Self {
                current: None,
                tool_counter,
                tool_ids: Vec::new(),
                saw_tool_call: false,
                stop_reason: StopReason::Pending,
                raw_stop_reason: None,
                prompt_block_error: None,
                response_id_seen: false,
                chunks: 0,
                label,
            }
        }

        async fn apply(
            &mut self,
            chunk: &Value,
            model: &Model,
            sender: &mut AssistantStreamSender,
        ) -> Result<(), ProviderFailure> {
            self.chunks += 1;
            if let Some(feedback) = chunk.get("promptFeedback")
                && feedback.get("blockReason").is_some()
                && self.prompt_block_error.is_none()
            {
                self.prompt_block_error = Some(
                    sender
                        .publication()
                        .text_diagnostic(|field| prompt_block_error(self.label, feedback, field)),
                );
            }
            // `output.responseId ||= chunk.responseId` — first non-empty.
            if !self.response_id_seen
                && let Some(id) = chunk.get("responseId").and_then(Value::as_str)
                && !id.is_empty()
            {
                self.response_id_seen = true;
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
                self.stop_reason = stop_reason(finish)
                    .map_err(|other| sender.publication().unhandled_stop(other))?;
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
                self.apply_text_part(part, text, sender).await?;
            }
            if part.get("functionCall").is_some() {
                self.apply_function_call_part(part, sender).await?;
            }
            Ok(())
        }

        async fn apply_text_part(
            &mut self,
            part: &Value,
            text: &str,
            sender: &mut AssistantStreamSender,
        ) -> Result<(), String> {
            let thinking = is_thinking_part(part);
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
                    let signature_changed =
                        update_thought_signature(&mut block.thinking_signature, signature);
                    let index = *index;
                    // Patch the pre-delta block: the public delta event
                    // itself appends `text` in the consumer's fold.
                    if signature_changed {
                        sender
                            .patch(index, AssistantContentBlock::Thinking(block.clone()))
                            .await
                            .map_err(|_| closed())?;
                    }
                    block.thinking.push_str(text);
                    sender
                        .thinking_delta(index, text)
                        .await
                        .map_err(|_| closed())?;
                }
                Some(OpenBlock::Text(index, block)) => {
                    let signature_changed =
                        update_thought_signature(&mut block.text_signature, signature);
                    let index = *index;
                    // Patch the pre-delta block: the public delta event
                    // itself appends `text` in the consumer's fold.
                    if signature_changed {
                        sender
                            .patch(index, AssistantContentBlock::Text(block.clone()))
                            .await
                            .map_err(|_| closed())?;
                    }
                    block.text.push_str(text);
                    sender.text_delta(index, text).await.map_err(|_| closed())?;
                }
                None => {}
            }
            Ok(())
        }

        async fn apply_function_call_part(
            &mut self,
            part: &Value,
            sender: &mut AssistantStreamSender,
        ) -> Result<(), String> {
            let Some(call) = part.get("functionCall") else {
                return Ok(());
            };
            self.close_current(sender).await?;
            let name = call
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            // The id is the provider's unless missing or a duplicate
            // of an earlier one (`needsNewId`); generated ids embed the
            // wall clock and the counter. Upstream's counter is
            // module-level; here it is per instance — the ids are
            // opaque unique strings either way (design §9).
            let provided = call.get("id").and_then(Value::as_str);
            let needs_new = match provided {
                Some(id) if !id.is_empty() => self.tool_ids.iter().any(|seen| seen == id),
                _ => true,
            };
            let id = if needs_new {
                let counter = self
                    .tool_counter
                    .fetch_add(1, Ordering::Relaxed)
                    .wrapping_add(1);
                format!("{name}_{}_{counter}", crate::stream::accumulator::wall_ms())
            } else {
                provided.unwrap_or_default().to_owned()
            };
            self.tool_ids.push(id.clone());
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
            let delta = crate::json::to_string(&tool_call.arguments).unwrap_or_default();
            let index = sender
                .toolcall_start(tool_call)
                .await
                .map_err(|_| closed())?;
            sender
                .toolcall_delta(index, &delta)
                .await
                .map_err(|_| closed())?;
            sender.toolcall_end(index).await.map_err(|_| closed())?;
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
        ) -> Result<DoneReason, ProviderFailure> {
            self.close_current(sender).await?;
            if self.stop_reason == StopReason::Pending {
                if let Some(error) = self.prompt_block_error {
                    return Err(error.into());
                }
                let label = if self.chunks == 1 { "chunk" } else { "chunks" };
                return Err(sender
                    .publication()
                    .text_diagnostic(|_| {
                        format!(
                            "{} stream ended without a finish reason after receiving {} {label}",
                            self.label, self.chunks
                        )
                    })
                    .into());
            }
            if matches!(self.stop_reason, StopReason::Aborted | StopReason::Error) {
                return Err(self.raw_stop_reason.as_ref().map_or_else(
                    || TerminalDiagnostic::fixed("An unknown error occurred").into(),
                    |raw| sender.publication().stopped_with(raw).into(),
                ));
            }
            Ok(match self.stop_reason {
                StopReason::Length => DoneReason::Length,
                StopReason::ToolUse => DoneReason::ToolUse,
                // Stop — and the states upstream's default shields us
                // from, already early-returned above.
                _ => DoneReason::Stop,
            })
        }
    }

    /// Update a block's thought signature in place; returns whether it changed.
    fn update_thought_signature(slot: &mut Option<String>, incoming: Option<&str>) -> bool {
        let Some(value) = incoming.filter(|value| !value.is_empty()) else {
            return false;
        };
        if slot.as_deref() == Some(value) {
            return false;
        }
        match slot {
            Some(existing) => value.clone_into(existing),
            None => *slot = Some(value.to_owned()),
        }
        true
    }

    #[cfg(test)]
    #[expect(clippy::panic, reason = "test code asserts freely")]
    mod tests {
        use super::GoogleRecordBuffer;
        use crate::http::sse::MAX_SSE_EVENT_BYTES;

        /// Scanning a delimiter-less input in chunks examines each byte once
        /// plus the constant overlap needed for a cross-chunk delimiter.
        #[test]
        fn delimiter_scanning_is_linear_across_chunks() {
            let mut records = GoogleRecordBuffer::new();
            let chunk = vec![b'a'; 1024];
            for _ in 0..128 {
                records.push(&chunk);
                assert!(records.next_segment().unwrap_or(None).is_none());
            }
            let input = 128 * 1024;
            let overlap_allowance = 3 * 128;
            assert!(
                records.scanned_positions.get() <= input + overlap_allowance,
                "scanned {} positions for {input} input bytes",
                records.scanned_positions.get()
            );
        }

        /// A record of exactly the cap is accepted when its CRLF delimiter
        /// itself straddles later chunks.
        #[test]
        fn delimiter_at_the_cap_boundary_is_not_overflow() {
            let mut records = GoogleRecordBuffer::new();
            records.push(&vec![b'a'; MAX_SSE_EVENT_BYTES]);
            assert!(records.next_segment().unwrap_or(None).is_none());
            records.push(b"\r");
            assert!(records.next_segment().unwrap_or(None).is_none());
            for byte in b"\n\r" {
                records.push(&[*byte]);
                assert!(records.next_segment().unwrap_or(None).is_none());
            }
            records.push(b"\n");
            let segment = records
                .next_segment()
                .unwrap_or(None)
                .unwrap_or_else(|| panic!("expected the completed record"));
            assert_eq!(segment.len(), MAX_SSE_EVENT_BYTES);
        }
    }
}

#[cfg(test)]
mod model_pattern_tests {
    use super::{gemini3_pro_flash, gemma4};

    /// Prefixed Gemini 3 names match on UTF-8 character boundaries.
    #[test]
    fn non_ascii_prefixed_gemini3_matches_thinking_level_pattern() {
        assert!(gemini3_pro_flash("é-gemini-3-flash-custom"));
    }

    /// Both hosted Gemma 4 naming forms match behind a non-ASCII prefix.
    #[test]
    fn non_ascii_prefixed_gemma4_matches_thinking_level_pattern() {
        assert!(gemma4("é-gemma4-custom"));
        assert!(gemma4("é-gemma-4-custom"));
    }
}
