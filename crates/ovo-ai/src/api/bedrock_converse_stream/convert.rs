// Ported from earendil-works/pi packages/ai/src/api/bedrock-converse-stream.ts (MIT).
//! Message conversion and schema-ordered wire serialization for Bedrock.

use std::fmt::Write as _;

use base64::Engine as _;
use serde_json::{Map, Value, json};

use super::{BedrockPrepareError, MalformedBedrockPayload};
use crate::api::constrained_sampling::{
    json_schema_tool_parameters, prefers_json_schema_strict_sampling,
    resolve_json_schema_strict_sampling,
};
use crate::auth::env::Env;
use crate::options::CacheRetention;
use crate::transcript::{TranscriptContext, without_initial_system_message};
use crate::types::content::{AssistantContentBlock, TextOrBlocksWithImages, UserContentBlock};
use crate::types::message::Message;
use crate::types::model::Model;
use crate::types::tool::Tool;

const EMPTY_TEXT_PLACEHOLDER: &str = "<empty>";

/// The result of converting the current tools.
pub(super) struct ToolConversion {
    /// The hook-visible `toolConfig` value.
    pub(super) tool_config: Option<Value>,
    /// Whether a strict-preferred tool is still sent as strict.
    pub(super) has_preferred_strict_tools: bool,
}

/// `convertToolConfig`.
///
/// # Errors
/// Upstream's incompatible-required-tool and strict-schema errors.
pub(super) fn convert_tool_config(
    tools: &[Tool],
    tool_choice: Option<&Value>,
    supports_strict_mode: bool,
    disable_preferred_strict_tools: bool,
) -> Result<ToolConversion, BedrockPrepareError> {
    if tools.is_empty() || tool_choice.and_then(Value::as_str) == Some("none") {
        return Ok(ToolConversion {
            tool_config: None,
            has_preferred_strict_tools: false,
        });
    }
    let mut has_preferred_strict_tools = false;
    let mut bedrock_tools = Vec::with_capacity(tools.len());
    for tool in tools {
        let preferred = prefers_json_schema_strict_sampling(tool);
        let strict = if disable_preferred_strict_tools && preferred {
            None
        } else {
            resolve_json_schema_strict_sampling(tool, supports_strict_mode, None)?
        };
        if strict == Some(true) && preferred {
            has_preferred_strict_tools = true;
        }
        let parameters = json_schema_tool_parameters(tool, strict)?;
        let mut tool_spec = Map::new();
        tool_spec.insert("name".into(), Value::from(tool.name.clone()));
        tool_spec.insert("description".into(), Value::from(tool.description.clone()));
        tool_spec.insert(
            "inputSchema".into(),
            json!({ "json": Value::Object(parameters) }),
        );
        if strict == Some(true) {
            tool_spec.insert("strict".into(), Value::from(true));
        }
        bedrock_tools.push(json!({ "toolSpec": tool_spec }));
    }
    let mut choice = None;
    match tool_choice {
        Some(Value::String(kind)) if kind == "auto" => choice = Some(json!({ "auto": {} })),
        Some(Value::String(kind)) if kind == "any" => choice = Some(json!({ "any": {} })),
        Some(Value::Object(object))
            if object.get("type").and_then(Value::as_str) == Some("tool") =>
        {
            if let Some(name) = object.get("name").and_then(Value::as_str) {
                choice = Some(json!({ "tool": { "name": name } }));
            }
        }
        _ => {}
    }
    let mut tool_config = Map::new();
    tool_config.insert("tools".into(), Value::Array(bedrock_tools));
    if let Some(choice) = choice {
        tool_config.insert("toolChoice".into(), choice);
    }
    Ok(ToolConversion {
        tool_config: Some(Value::Object(tool_config)),
        has_preferred_strict_tools,
    })
}

/// `normalizeToolCallId`: invalid characters become one underscore per
/// UTF-16 code unit and the result is capped at 64 UTF-16 code units.
#[must_use]
pub(super) fn normalize_tool_call_id(
    id: &str,
    _model: &Model,
    _source: &crate::types::message::AssistantMessage,
) -> String {
    let sanitized = crate::text::replace_non_id_chars(id);
    crate::text::js_slice(&sanitized, 0, 64).to_owned()
}

fn create_nonblank_text_block(text: &str) -> Option<Value> {
    let sanitized = crate::text::sanitize_surrogates(text);
    (!crate::text::js_trim(sanitized).is_empty()).then(|| json!({ "text": sanitized }))
}

fn create_required_text_block(text: &str) -> Value {
    create_nonblank_text_block(text).unwrap_or_else(|| json!({ "text": EMPTY_TEXT_PLACEHOLDER }))
}

const fn is_ascii_base64_whitespace(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | b'\x0c' | b'\r' | b' ')
}

/// Canonical-padding engine: input length must be a multiple of four with
/// correct end padding, nonzero trailing bits are accepted like Node `atob`.
static PADDED_BASE64_ENGINE: base64::engine::general_purpose::GeneralPurpose =
    base64::engine::general_purpose::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::general_purpose::GeneralPurposeConfig::new()
            .with_decode_allow_trailing_bits(true),
    );

/// No-padding engine for inputs without `=`, again with `atob` trailing-bit
/// tolerance. Inputs of length one modulo four are invalid in both forms.
static UNPADDED_BASE64_ENGINE: base64::engine::general_purpose::GeneralPurpose =
    base64::engine::general_purpose::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::general_purpose::GeneralPurposeConfig::new()
            .with_encode_padding(false)
            .with_decode_padding_mode(base64::engine::DecodePaddingMode::RequireNone)
            .with_decode_allow_trailing_bits(true),
    );

/// `atob` followed by canonical `btoa`: ASCII whitespace is dropped, an input
/// containing `=` must be canonically padded, one without must need none, and
/// the engines check alphabet, length and padding. Used for image data,
/// redacted reasoning and every schema blob, so one canonical base64 string
/// is the only blob form inside preparation.
fn canonical_base64(data: &str) -> Result<String, BedrockPrepareError> {
    if !data.is_ascii() {
        return Err(BedrockPrepareError::InvalidBase64);
    }
    let filtered: Vec<u8> = data
        .bytes()
        .filter(|byte| !is_ascii_base64_whitespace(*byte))
        .collect();
    let engine = if filtered.contains(&b'=') {
        &PADDED_BASE64_ENGINE
    } else {
        &UNPADDED_BASE64_ENGINE
    };
    let bytes = engine
        .decode(&filtered)
        .map_err(|_| BedrockPrepareError::InvalidBase64)?;
    Ok(PADDED_BASE64_ENGINE.encode(&bytes))
}

/// `createImageBlock`, returning the inner image object in upstream's key
/// insertion order (`source` before `format`).
fn create_image_block(mime_type: &str, data: &str) -> Result<Value, BedrockPrepareError> {
    let format = match mime_type {
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => return Err(BedrockPrepareError::UnsupportedImage(mime_type.to_owned())),
    };
    let mut source = Map::new();
    source.insert("bytes".into(), Value::from(canonical_base64(data)?));
    let mut image = Map::new();
    image.insert("source".into(), Value::Object(source));
    image.insert("format".into(), Value::from(format));
    Ok(Value::Object(image))
}

/// `sanitizeBedrockDocument`: recursively remove empty object keys.
fn sanitize_bedrock_document(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sanitize_bedrock_document).collect()),
        Value::Object(object) => object
            .iter()
            .filter(|(key, _)| !key.is_empty())
            .map(|(key, nested)| (key.clone(), sanitize_bedrock_document(nested)))
            .collect::<Map<String, Value>>()
            .into(),
        _ => value.clone(),
    }
}

fn convert_tool_result_content(
    content: &[UserContentBlock],
) -> Result<Vec<Value>, BedrockPrepareError> {
    let mut result = Vec::new();
    for block in content {
        match block {
            UserContentBlock::Image(image) => {
                result.push(json!({ "image": create_image_block(&image.mime_type, &image.data)? }));
            }
            UserContentBlock::Text(text) => {
                if let Some(text_block) = create_nonblank_text_block(&text.text) {
                    result.push(text_block);
                }
            }
        }
    }
    if result.is_empty() {
        result.push(json!({ "text": EMPTY_TEXT_PLACEHOLDER }));
    }
    Ok(result)
}

fn supports_reasoning_replay(model: &Model) -> bool {
    model
        .compat
        .as_ref()
        .and_then(|compat| compat.get("supportsReasoningReplay"))
        .and_then(Value::as_bool)
        != Some(false)
}

fn convert_redacted_thinking_block(
    thinking: &crate::types::content::ThinkingContent,
) -> Option<Value> {
    let signature = thinking.thinking_signature.as_deref()?;
    // A hand-edited session can hold a signature that is not base64; like pi,
    // drop that block instead of failing the whole request.
    let Ok(canonical) = canonical_base64(signature) else {
        return None;
    };
    if canonical.is_empty() {
        return None;
    }
    let mut reasoning_content = Map::new();
    reasoning_content.insert("redactedContent".into(), Value::from(canonical));
    Some(json!({ "reasoningContent": reasoning_content }))
}

fn convert_thinking_block(
    thinking: &crate::types::content::ThinkingContent,
    model: &Model,
) -> Option<Value> {
    if !supports_reasoning_replay(model) {
        return None;
    }
    if thinking.redacted == Some(true) {
        return convert_redacted_thinking_block(thinking);
    }
    let text = crate::text::sanitize_surrogates(&thinking.thinking);
    if crate::text::js_trim(text).is_empty() {
        return None;
    }
    if !super::is_anthropic_claude_model(model) {
        return Some(json!({
            "reasoningContent": {
                "reasoningText": { "text": text },
            },
        }));
    }
    let signature = thinking.thinking_signature.as_deref();
    if signature.is_none_or(|signature| crate::text::js_trim(signature).is_empty()) {
        return Some(json!({ "text": text }));
    }
    Some(json!({
        "reasoningContent": {
            "reasoningText": {
                "text": text,
                "signature": signature.unwrap_or_default(),
            },
        },
    }))
}

fn convert_assistant_content(
    message: &crate::types::message::AssistantMessage,
    model: &Model,
) -> Vec<Value> {
    let mut blocks = Vec::new();
    for content_block in &message.content {
        match content_block {
            AssistantContentBlock::Text(text) => {
                if let Some(text_block) = create_nonblank_text_block(&text.text) {
                    blocks.push(text_block);
                }
            }
            AssistantContentBlock::ToolCall(call) => {
                let mut tool_use = Map::new();
                tool_use.insert("toolUseId".into(), Value::from(call.id.clone()));
                tool_use.insert("name".into(), Value::from(call.name.clone()));
                tool_use.insert(
                    "input".into(),
                    sanitize_bedrock_document(&Value::Object(call.arguments.clone())),
                );
                blocks.push(json!({ "toolUse": tool_use }));
            }
            AssistantContentBlock::Thinking(thinking) => {
                if let Some(thinking_block) = convert_thinking_block(thinking, model) {
                    blocks.push(thinking_block);
                }
            }
        }
    }
    blocks
}

fn convert_user_content_block(
    block: &UserContentBlock,
) -> Result<Option<Value>, BedrockPrepareError> {
    match block {
        UserContentBlock::Text(text) => Ok(create_nonblank_text_block(&text.text)),
        UserContentBlock::Image(image) => Ok(Some(
            json!({ "image": create_image_block(&image.mime_type, &image.data)? }),
        )),
    }
}

fn convert_error_images(
    split: &crate::transform::SplitErrorToolResult,
) -> Result<Vec<Value>, BedrockPrepareError> {
    let mut blocks = vec![json!({ "text": split.caption })];
    for image in &split.images {
        blocks.push(json!({ "image": create_image_block(&image.mime_type, &image.data)? }));
    }
    Ok(blocks)
}

fn convert_tool_result_group(
    transformed: &[Message],
    start: usize,
    model: &Model,
) -> Result<(Value, usize), BedrockPrepareError> {
    let mut tool_results = Vec::new();
    let mut error_images: Vec<Value> = Vec::new();
    let mut end = start;
    while let Some(Message::ToolResult(tool_result)) = transformed.get(end) {
        let split = if super::is_anthropic_claude_model(model) {
            crate::transform::split_error_tool_result_images(tool_result)
        } else {
            None
        };
        let content_source = split
            .as_ref()
            .map_or(&tool_result.content, |split| &split.content);
        let content = convert_tool_result_content(content_source)?;
        let mut converted = Map::new();
        converted.insert(
            "toolUseId".into(),
            Value::from(tool_result.tool_call_id.clone()),
        );
        converted.insert("content".into(), Value::Array(content));
        converted.insert(
            "status".into(),
            Value::from(if tool_result.is_error {
                "error"
            } else {
                "success"
            }),
        );
        tool_results.push(json!({ "toolResult": converted }));
        if let Some(split) = split {
            error_images.extend(convert_error_images(&split)?);
        }
        end += 1;
    }
    tool_results.extend(error_images);
    Ok((json!({ "role": "user", "content": tool_results }), end))
}

fn cache_point(cache_retention: CacheRetention) -> Value {
    let mut cache_point = Map::new();
    cache_point.insert("type".into(), Value::from("default"));
    if cache_retention == CacheRetention::Long {
        cache_point.insert("ttl".into(), Value::from("1h"));
    }
    json!({ "cachePoint": cache_point })
}

/// User content becomes blocks in order, with one `<empty>` placeholder when
/// a block list produced nothing but blank or unsupported blocks.
fn convert_user_content(
    content: &TextOrBlocksWithImages,
) -> Result<Vec<Value>, BedrockPrepareError> {
    let mut converted = Vec::new();
    match content {
        TextOrBlocksWithImages::Text(text) => {
            converted.push(create_required_text_block(text));
        }
        TextOrBlocksWithImages::Blocks(blocks) => {
            for content_block in blocks {
                if let Some(block) = convert_user_content_block(content_block)? {
                    converted.push(block);
                }
            }
            if converted.is_empty() {
                converted.push(json!({ "text": EMPTY_TEXT_PLACEHOLDER }));
            }
        }
    }
    Ok(converted)
}

/// `convertMessages`.
///
/// # Errors
/// Upstream's unsupported-image and invalid-base64 errors.
pub(super) fn convert_messages(
    context: &TranscriptContext,
    model: &Model,
    cache_retention: CacheRetention,
    env: Option<&Map<String, Value>>,
    ambient_env: &dyn Env,
) -> Result<Vec<Value>, BedrockPrepareError> {
    let normalize =
        |id: &str, target_model: &Model, source: &crate::types::message::AssistantMessage| {
            normalize_tool_call_id(id, target_model, source)
        };
    let transformed = crate::transform::transform_messages(
        without_initial_system_message(context.messages()),
        model,
        Some(&normalize),
    );
    let mut result = Vec::new();
    let mut index = 0usize;
    while let Some(message) = transformed.get(index) {
        match message {
            Message::User(user) => {
                let content = convert_user_content(&user.content)?;
                result.push(json!({ "role": "user", "content": content }));
            }
            Message::Assistant(assistant) => {
                let content = convert_assistant_content(assistant, model);
                if !assistant.content.is_empty() && !content.is_empty() {
                    result.push(json!({ "role": "assistant", "content": content }));
                }
            }
            Message::ToolResult(_) => {
                let (grouped, end) = convert_tool_result_group(&transformed, index, model)?;
                result.push(grouped);
                index = end - 1;
            }
            Message::System(_) => {}
        }
        index += 1;
    }
    if cache_retention != CacheRetention::None
        && super::supports_prompt_caching(model, env, ambient_env)
        && let Some(Value::Object(last)) = result.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(Value::Array(content)) = last.get_mut("content")
    {
        content.push(cache_point(cache_retention));
    }
    Ok(result)
}

/// The serialized command target.
pub(super) struct WireCommand {
    /// The encoded operation path.
    pub(super) path: String,
    /// The exact JSON body bytes.
    pub(super) body: Vec<u8>,
}

/// The subset of Smithy shapes needed to serialize a `ConverseStream` input.
///
/// Struct members are listed in the pinned SDK's schema order; serialization
/// follows that order rather than hook/object insertion order. The `usize` is
/// the schema's trailing number: the count of leading members, in that order,
/// that must be present and non-null in a hook replacement.
enum WireShape {
    String,
    Number,
    Boolean,
    Document,
    Blob,
    List(&'static Self),
    Map(&'static Self),
    Struct(&'static [(&'static str, &'static Self)], usize),
    Union(&'static [(&'static str, &'static Self)]),
}

static STRING: WireShape = WireShape::String;
static NUMBER: WireShape = WireShape::Number;
static BOOLEAN: WireShape = WireShape::Boolean;
static DOCUMENT: WireShape = WireShape::Document;
static BLOB: WireShape = WireShape::Blob;
static STRING_LIST: WireShape = WireShape::List(&STRING);

static S3_LOCATION: WireShape = WireShape::Struct(&[("uri", &STRING), ("bucketOwner", &STRING)], 1);
static ERROR_BLOCK: WireShape = WireShape::Struct(&[("message", &STRING)], 0);
static IMAGE_SOURCE: WireShape =
    WireShape::Union(&[("bytes", &BLOB), ("s3Location", &S3_LOCATION)]);
static IMAGE_BLOCK: WireShape = WireShape::Struct(
    &[
        ("format", &STRING),
        ("source", &IMAGE_SOURCE),
        ("error", &ERROR_BLOCK),
    ],
    2,
);
static DOCUMENT_CONTENT_BLOCK: WireShape = WireShape::Union(&[("text", &STRING)]);
static DOCUMENT_CONTENT_BLOCKS: WireShape = WireShape::List(&DOCUMENT_CONTENT_BLOCK);
static DOCUMENT_SOURCE: WireShape = WireShape::Union(&[
    ("bytes", &BLOB),
    ("s3Location", &S3_LOCATION),
    ("text", &STRING),
    ("content", &DOCUMENT_CONTENT_BLOCKS),
]);
static CITATIONS_CONFIG: WireShape = WireShape::Struct(&[("enabled", &BOOLEAN)], 1);
static DOCUMENT_BLOCK: WireShape = WireShape::Struct(
    &[
        ("name", &STRING),
        ("source", &DOCUMENT_SOURCE),
        ("format", &STRING),
        ("context", &STRING),
        ("citations", &CITATIONS_CONFIG),
    ],
    2,
);
static VIDEO_SOURCE: WireShape =
    WireShape::Union(&[("bytes", &BLOB), ("s3Location", &S3_LOCATION)]);
static VIDEO_BLOCK: WireShape =
    WireShape::Struct(&[("format", &STRING), ("source", &VIDEO_SOURCE)], 2);
static AUDIO_SOURCE: WireShape =
    WireShape::Union(&[("bytes", &BLOB), ("s3Location", &S3_LOCATION)]);
static AUDIO_BLOCK: WireShape = WireShape::Struct(
    &[
        ("format", &STRING),
        ("source", &AUDIO_SOURCE),
        ("error", &ERROR_BLOCK),
    ],
    2,
);
static TOOL_USE_BLOCK: WireShape = WireShape::Struct(
    &[
        ("toolUseId", &STRING),
        ("name", &STRING),
        ("input", &DOCUMENT),
        ("type", &STRING),
    ],
    3,
);
static SEARCH_RESULT_CONTENT_BLOCK: WireShape = WireShape::Struct(&[("text", &STRING)], 1);
static SEARCH_RESULT_CONTENT_BLOCKS: WireShape = WireShape::List(&SEARCH_RESULT_CONTENT_BLOCK);
static SEARCH_RESULT_BLOCK: WireShape = WireShape::Struct(
    &[
        ("source", &STRING),
        ("title", &STRING),
        ("content", &SEARCH_RESULT_CONTENT_BLOCKS),
        ("citations", &CITATIONS_CONFIG),
    ],
    3,
);
static TOOL_RESULT_CONTENT_BLOCK: WireShape = WireShape::Union(&[
    ("json", &DOCUMENT),
    ("text", &STRING),
    ("image", &IMAGE_BLOCK),
    ("document", &DOCUMENT_BLOCK),
    ("video", &VIDEO_BLOCK),
    ("searchResult", &SEARCH_RESULT_BLOCK),
]);
static TOOL_RESULT_CONTENT_BLOCKS: WireShape = WireShape::List(&TOOL_RESULT_CONTENT_BLOCK);
static TOOL_RESULT_BLOCK: WireShape = WireShape::Struct(
    &[
        ("toolUseId", &STRING),
        ("content", &TOOL_RESULT_CONTENT_BLOCKS),
        ("status", &STRING),
        ("type", &STRING),
    ],
    2,
);
static GUARDRAIL_CONVERSE_TEXT_BLOCK: WireShape =
    WireShape::Struct(&[("text", &STRING), ("qualifiers", &STRING_LIST)], 1);
static GUARDRAIL_CONVERSE_IMAGE_SOURCE: WireShape = WireShape::Union(&[("bytes", &BLOB)]);
static GUARDRAIL_CONVERSE_IMAGE_BLOCK: WireShape = WireShape::Struct(
    &[
        ("format", &STRING),
        ("source", &GUARDRAIL_CONVERSE_IMAGE_SOURCE),
    ],
    2,
);
static GUARDRAIL_CONVERSE_CONTENT_BLOCK: WireShape = WireShape::Union(&[
    ("text", &GUARDRAIL_CONVERSE_TEXT_BLOCK),
    ("image", &GUARDRAIL_CONVERSE_IMAGE_BLOCK),
]);
static CACHE_POINT_BLOCK: WireShape = WireShape::Struct(&[("type", &STRING), ("ttl", &STRING)], 1);
static REASONING_TEXT_BLOCK: WireShape =
    WireShape::Struct(&[("text", &STRING), ("signature", &STRING)], 1);
static REASONING_CONTENT_BLOCK: WireShape = WireShape::Union(&[
    ("reasoningText", &REASONING_TEXT_BLOCK),
    ("redactedContent", &BLOB),
]);
static CITATION_GENERATED_CONTENT: WireShape = WireShape::Union(&[("text", &STRING)]);
static CITATION_GENERATED_CONTENT_LIST: WireShape = WireShape::List(&CITATION_GENERATED_CONTENT);
static CITATION_SOURCE_CONTENT: WireShape = WireShape::Union(&[("text", &STRING)]);
static CITATION_SOURCE_CONTENT_LIST: WireShape = WireShape::List(&CITATION_SOURCE_CONTENT);
static WEB_LOCATION: WireShape = WireShape::Struct(&[("url", &STRING), ("domain", &STRING)], 0);
static DOCUMENT_CHAR_LOCATION: WireShape = WireShape::Struct(
    &[
        ("documentIndex", &NUMBER),
        ("start", &NUMBER),
        ("end", &NUMBER),
    ],
    0,
);
static DOCUMENT_PAGE_LOCATION: WireShape = WireShape::Struct(
    &[
        ("documentIndex", &NUMBER),
        ("start", &NUMBER),
        ("end", &NUMBER),
    ],
    0,
);
static DOCUMENT_CHUNK_LOCATION: WireShape = WireShape::Struct(
    &[
        ("documentIndex", &NUMBER),
        ("start", &NUMBER),
        ("end", &NUMBER),
    ],
    0,
);
static SEARCH_RESULT_LOCATION: WireShape = WireShape::Struct(
    &[
        ("searchResultIndex", &NUMBER),
        ("start", &NUMBER),
        ("end", &NUMBER),
    ],
    0,
);
static CITATION_LOCATION: WireShape = WireShape::Union(&[
    ("web", &WEB_LOCATION),
    ("documentChar", &DOCUMENT_CHAR_LOCATION),
    ("documentPage", &DOCUMENT_PAGE_LOCATION),
    ("documentChunk", &DOCUMENT_CHUNK_LOCATION),
    ("searchResultLocation", &SEARCH_RESULT_LOCATION),
]);
static CITATION: WireShape = WireShape::Struct(
    &[
        ("title", &STRING),
        ("source", &STRING),
        ("sourceContent", &CITATION_SOURCE_CONTENT_LIST),
        ("location", &CITATION_LOCATION),
    ],
    0,
);
static CITATIONS: WireShape = WireShape::List(&CITATION);
static CITATIONS_CONTENT_BLOCK: WireShape = WireShape::Struct(
    &[
        ("content", &CITATION_GENERATED_CONTENT_LIST),
        ("citations", &CITATIONS),
    ],
    0,
);
static TOOL_REFERENCE: WireShape = WireShape::Struct(
    &[
        ("type", &STRING),
        ("name", &STRING),
        ("serverName", &STRING),
    ],
    0,
);
static TOOL_ADDITION_BLOCK: WireShape = WireShape::Struct(&[("tool", &TOOL_REFERENCE)], 1);
static TOOL_REMOVAL_BLOCK: WireShape = WireShape::Struct(&[("tool", &TOOL_REFERENCE)], 1);
static CONTENT_BLOCK: WireShape = WireShape::Union(&[
    ("text", &STRING),
    ("image", &IMAGE_BLOCK),
    ("document", &DOCUMENT_BLOCK),
    ("video", &VIDEO_BLOCK),
    ("audio", &AUDIO_BLOCK),
    ("toolUse", &TOOL_USE_BLOCK),
    ("toolResult", &TOOL_RESULT_BLOCK),
    ("guardContent", &GUARDRAIL_CONVERSE_CONTENT_BLOCK),
    ("cachePoint", &CACHE_POINT_BLOCK),
    ("reasoningContent", &REASONING_CONTENT_BLOCK),
    ("citationsContent", &CITATIONS_CONTENT_BLOCK),
    ("searchResult", &SEARCH_RESULT_BLOCK),
    ("toolAddition", &TOOL_ADDITION_BLOCK),
    ("toolRemoval", &TOOL_REMOVAL_BLOCK),
]);
static CONTENT_BLOCKS: WireShape = WireShape::List(&CONTENT_BLOCK);
static MESSAGE: WireShape =
    WireShape::Struct(&[("role", &STRING), ("content", &CONTENT_BLOCKS)], 2);
static MESSAGES: WireShape = WireShape::List(&MESSAGE);
static SYSTEM_CONTENT_BLOCK: WireShape = WireShape::Union(&[
    ("text", &STRING),
    ("guardContent", &GUARDRAIL_CONVERSE_CONTENT_BLOCK),
    ("cachePoint", &CACHE_POINT_BLOCK),
]);
static SYSTEM_CONTENT_BLOCKS: WireShape = WireShape::List(&SYSTEM_CONTENT_BLOCK);
static INFERENCE_CONFIGURATION: WireShape = WireShape::Struct(
    &[
        ("maxTokens", &NUMBER),
        ("temperature", &NUMBER),
        ("topP", &NUMBER),
        ("stopSequences", &STRING_LIST),
    ],
    0,
);
static TOOL_INPUT_SCHEMA: WireShape = WireShape::Union(&[("json", &DOCUMENT)]);
static TOOL_SPECIFICATION: WireShape = WireShape::Struct(
    &[
        ("name", &STRING),
        ("inputSchema", &TOOL_INPUT_SCHEMA),
        ("description", &STRING),
        ("strict", &BOOLEAN),
    ],
    2,
);
static SYSTEM_TOOL: WireShape = WireShape::Struct(&[("name", &STRING)], 1);
static TOOL: WireShape = WireShape::Union(&[
    ("toolSpec", &TOOL_SPECIFICATION),
    ("systemTool", &SYSTEM_TOOL),
    ("cachePoint", &CACHE_POINT_BLOCK),
]);
static TOOLS: WireShape = WireShape::List(&TOOL);
static AUTO_TOOL_CHOICE: WireShape = WireShape::Struct(&[], 0);
static ANY_TOOL_CHOICE: WireShape = WireShape::Struct(&[], 0);
static SPECIFIC_TOOL_CHOICE: WireShape = WireShape::Struct(&[("name", &STRING)], 1);
static TOOL_CHOICE: WireShape = WireShape::Union(&[
    ("auto", &AUTO_TOOL_CHOICE),
    ("any", &ANY_TOOL_CHOICE),
    ("tool", &SPECIFIC_TOOL_CHOICE),
]);
static TOOL_CONFIGURATION: WireShape =
    WireShape::Struct(&[("tools", &TOOLS), ("toolChoice", &TOOL_CHOICE)], 1);
static GUARDRAIL_STREAM_CONFIGURATION: WireShape = WireShape::Struct(
    &[
        ("guardrailIdentifier", &STRING),
        ("guardrailVersion", &STRING),
        ("trace", &STRING),
        ("streamProcessingMode", &STRING),
    ],
    0,
);
static PROMPT_VARIABLE_VALUES: WireShape = WireShape::Union(&[("text", &STRING)]);
static PROMPT_VARIABLE_MAP: WireShape = WireShape::Map(&PROMPT_VARIABLE_VALUES);
static REQUEST_METADATA: WireShape = WireShape::Map(&STRING);
static PERFORMANCE_CONFIGURATION: WireShape = WireShape::Struct(&[("latency", &STRING)], 0);
static SERVICE_TIER: WireShape = WireShape::Struct(&[("type", &STRING)], 1);
static JSON_SCHEMA_DEFINITION: WireShape = WireShape::Struct(
    &[
        ("schema", &STRING),
        ("name", &STRING),
        ("description", &STRING),
    ],
    1,
);
static OUTPUT_FORMAT_STRUCTURE: WireShape =
    WireShape::Union(&[("jsonSchema", &JSON_SCHEMA_DEFINITION)]);
static OUTPUT_FORMAT: WireShape = WireShape::Struct(
    &[("type", &STRING), ("structure", &OUTPUT_FORMAT_STRUCTURE)],
    2,
);
static OUTPUT_CONFIG: WireShape =
    WireShape::Struct(&[("textFormat", &OUTPUT_FORMAT), ("effort", &STRING)], 0);

/// Body members in `ConverseStreamRequest` schema order, with the HTTP-labeled
/// `modelId` omitted from the body.
static CONVERSE_STREAM_BODY: WireShape = WireShape::Struct(
    &[
        ("messages", &MESSAGES),
        ("system", &SYSTEM_CONTENT_BLOCKS),
        ("inferenceConfig", &INFERENCE_CONFIGURATION),
        ("toolConfig", &TOOL_CONFIGURATION),
        ("guardrailConfig", &GUARDRAIL_STREAM_CONFIGURATION),
        ("additionalModelRequestFields", &DOCUMENT),
        ("promptVariables", &PROMPT_VARIABLE_MAP),
        ("additionalModelResponseFieldPaths", &STRING_LIST),
        ("requestMetadata", &REQUEST_METADATA),
        ("performanceConfig", &PERFORMANCE_CONFIGURATION),
        ("serviceTier", &SERVICE_TIER),
        ("outputConfig", &OUTPUT_CONFIG),
    ],
    0,
);

fn malformed(path: &str, expected: &str) -> BedrockPrepareError {
    MalformedBedrockPayload::new(path, expected).into()
}

/// Validate the invocation-log metadata contract documented by pi. Values
/// themselves are not included in errors: callers may put account or workload
/// identifiers in them.
pub(super) fn validate_request_metadata(
    object: &Map<String, Value>,
) -> Result<(), BedrockPrepareError> {
    const MAX_PAIRS: usize = 50;
    const MAX_KEY_UTF16: usize = 64;
    const MAX_VALUE_UTF16: usize = 256;
    if object.len() > MAX_PAIRS {
        return Err(malformed("$.requestMetadata", "at most 50 metadata pairs"));
    }
    for (key, value) in object {
        if crate::text::js_len(key) > MAX_KEY_UTF16 || key.starts_with("aws:") {
            return Err(malformed(
                "$.requestMetadata",
                "keys of at most 64 characters without the aws: prefix",
            ));
        }
        let value = value
            .as_str()
            .ok_or_else(|| malformed("$.requestMetadata", "string values"))?;
        if crate::text::js_len(value) > MAX_VALUE_UTF16 {
            return Err(malformed(
                "$.requestMetadata",
                "values of at most 256 characters",
            ));
        }
    }
    Ok(())
}

/// A schema blob is one canonical base64 string everywhere: in the converted
/// messages, in what the hook sees and in what it returns. Anything else,
/// including the indexed byte objects the SDK prints for `Uint8Array`, is
/// malformed in a hook replacement.
fn convert_blob(value: Value, path: &str) -> Result<Value, BedrockPrepareError> {
    let Value::String(text) = value else {
        return Err(malformed(path, "a canonical base64 blob string"));
    };
    let canonical =
        canonical_base64(&text).map_err(|_| malformed(path, "valid base64 blob data"))?;
    Ok(Value::from(canonical))
}

fn convert_shape(
    shape: &'static WireShape,
    value: Value,
    path: &str,
) -> Result<Option<Value>, BedrockPrepareError> {
    // Documents pass through verbatim, including null. Every other shape
    // treats null as absent.
    if value.is_null() && !matches!(shape, WireShape::Document) {
        return Ok(None);
    }
    match shape {
        WireShape::String => match value {
            Value::String(text) => Ok(Some(Value::String(text))),
            _ => Err(malformed(path, "a string")),
        },
        WireShape::Number => match value {
            Value::Number(number) => Ok(Some(Value::Number(number))),
            _ => Err(malformed(path, "a number")),
        },
        WireShape::Boolean => match value {
            Value::Bool(flag) => Ok(Some(Value::Bool(flag))),
            _ => Err(malformed(path, "a boolean")),
        },
        WireShape::Document => Ok(Some(value)),
        WireShape::Blob => convert_blob(value, path).map(Some),
        WireShape::List(item_shape) => convert_list(item_shape, value, path),
        WireShape::Map(value_shape) => convert_map(value_shape, value, path),
        WireShape::Struct(members, required_count) => {
            convert_composite(shape, members, *required_count, value, path)
        }
        WireShape::Union(members) => convert_composite(shape, members, 0, value, path),
    }
}

fn convert_list(
    item_shape: &'static WireShape,
    value: Value,
    path: &str,
) -> Result<Option<Value>, BedrockPrepareError> {
    let Value::Array(items) = value else {
        return Err(malformed(path, "an array"));
    };
    let mut converted = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        if let Some(item) = convert_shape(item_shape, item, &format!("{path}[{index}]"))? {
            converted.push(item);
        }
    }
    Ok(Some(Value::Array(converted)))
}

fn convert_map(
    value_shape: &'static WireShape,
    value: Value,
    path: &str,
) -> Result<Option<Value>, BedrockPrepareError> {
    let Value::Object(object) = value else {
        return Err(malformed(path, "an object"));
    };
    let mut converted = Map::new();
    for (key, item) in object {
        if let Some(item) = convert_shape(value_shape, item, &format!("{path}.{key}"))? {
            converted.insert(key, item);
        }
    }
    Ok(Some(Value::Object(converted)))
}

fn convert_composite(
    shape: &'static WireShape,
    members: &'static [(&'static str, &'static WireShape)],
    required_count: usize,
    value: Value,
    path: &str,
) -> Result<Option<Value>, BedrockPrepareError> {
    let Value::Object(mut object) = value else {
        return Err(malformed(path, "an object"));
    };
    // In the SDK schema the trailing number of a structure counts its leading
    // required members in schema order, not a bitmask over all members.
    for (member, _) in members.iter().take(required_count) {
        if object.get(*member).is_none_or(Value::is_null) {
            return Err(malformed(
                &format!("{path}.{member}"),
                "a value for a required member",
            ));
        }
    }
    let mut converted = Map::new();
    for (member, member_shape) in members {
        if object.get(*member).is_some_and(Value::is_null) {
            // A null schema member is absent from the serializer output,
            // but remains eligible for the SDK's `__type` overflow copy.
            continue;
        }
        let Some(item) = object.shift_remove(*member) else {
            continue;
        };
        if let Some(item) = convert_shape(member_shape, item, &format!("{path}.{member}"))? {
            converted.insert((*member).to_owned(), item);
        }
    }
    let has_type = object.get("__type").and_then(Value::as_str).is_some();
    let unknown = object
        .get("$unknown")
        .and_then(Value::as_array)
        .and_then(|unknown| Some((unknown.first()?.as_str()?, unknown.get(1)?)))
        .map(|(key, item)| (key.to_owned(), item.clone()));
    if converted.is_empty() && matches!(shape, WireShape::Union(_)) {
        // The SDK's `else if` means `__type` passthrough does not run
        // for an otherwise empty union, whether or not `$unknown` was usable.
        if let Some((key, item)) = unknown {
            converted.insert(key, item);
        }
    } else if has_type {
        copy_type_overflow(&mut converted, object, path);
    }
    Ok(Some(Value::Object(converted)))
}

/// Copy the keys the schema did not claim, as the SDK serializer does for an
/// object carrying a string `__type`. `modelId` is an HTTP label only: the
/// SDK's generic overflow would copy it into the body at the root, while the
/// slice contract reserves it for the path.
fn copy_type_overflow(converted: &mut Map<String, Value>, object: Map<String, Value>, path: &str) {
    for (key, item) in object {
        let root_model_id = path == "$" && key == "modelId";
        if !root_model_id && !converted.contains_key(&key) {
            converted.insert(key, item);
        }
    }
}

/// `extendedEncodeURIComponent`: `encodeURIComponent` plus the RFC 3986
/// escaping of `!'()*` used by Smithy HTTP labels.
fn extended_encode_uri_component(text: &str) -> String {
    let mut encoded = String::new();
    for byte in text.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(*byte));
        } else {
            let _written = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// Validate, schema-convert and serialize the hook-visible command input.
///
/// # Errors
/// Malformed replacement shapes, a missing/non-string `modelId`, blob byte
/// representation errors and JSON serialization errors.
pub(super) fn serialize_command_input(input: Value) -> Result<WireCommand, BedrockPrepareError> {
    let object = input
        .as_object()
        .ok_or(BedrockPrepareError::MissingModelId)?;
    // The SDK rejects only an absent or null label; an empty string is
    // serialized into the path like any other value.
    let model_id = object
        .get("modelId")
        .and_then(Value::as_str)
        .ok_or(BedrockPrepareError::MissingModelId)?
        .to_owned();
    // Validate the raw replacement before schema conversion. Smithy maps drop
    // null entries, which would otherwise hide invalid values and lower the
    // pair count after the caller supplied them.
    if let Some(metadata) = object.get("requestMetadata").and_then(Value::as_object) {
        validate_request_metadata(metadata)?;
    }
    let body = convert_shape(&CONVERSE_STREAM_BODY, input, "$")?
        .ok_or_else(|| malformed("$", "a request object"))?;
    let body = crate::json::to_vec(&body)?;
    Ok(WireCommand {
        path: format!(
            "/model/{}/converse-stream",
            extended_encode_uri_component(&model_id)
        ),
        body,
    })
}
