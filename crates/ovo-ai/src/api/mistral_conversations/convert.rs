// Ported from earendil-works/pi packages/ai/src/api/mistral-conversations.ts (MIT).
//! Request conversion for `mistral-conversations`: upstream `toChatMessages`,
//! `buildToolResultText`, `toFunctionTools`, `buildChatPayload` and
//! `toMistralWirePayload`.

use serde_json::{Map, Value};

use super::MistralOptions;
use crate::api::constrained_sampling::{
    json_schema_tool_parameters, resolve_json_schema_strict_sampling,
};
use crate::json::is_truthy;
use crate::text::{
    get_system_message_text, js_trim, render_system_message_update, sanitize_surrogates,
};
use crate::transcript::{TranscriptContext, get_current_tools};
use crate::types::content::{AssistantContentBlock, ImageContent, ToolCall, UserContentBlock};
use crate::types::message::{
    AssistantMessage, Message, SystemMessage, ToolResultMessage, UserMessage,
};
use crate::types::model::ModelInputModality;

fn object(entries: impl IntoIterator<Item = (&'static str, Value)>) -> Value {
    let mut object = Map::new();
    for (key, value) in entries {
        object.insert(key.to_owned(), value);
    }
    Value::Object(object)
}

fn text_chunk(text: &str) -> Value {
    object([("type", Value::from("text")), ("text", Value::from(text))])
}

fn image_chunk(image: &ImageContent) -> Value {
    object([
        ("type", Value::from("image_url")),
        (
            "imageUrl",
            Value::from(format!("data:{};base64,{}", image.mime_type, image.data)),
        ),
    ])
}

/// `buildToolResultText` — trim first, then apply the error prefix and the
/// omitted/attached-image captions in upstream's exact order.
fn build_tool_result_text(
    text: &str,
    has_images: bool,
    supports_images: bool,
    is_error: bool,
) -> String {
    let trimmed = js_trim(text);
    let error_prefix = if is_error { "[tool error] " } else { "" };
    if !trimmed.is_empty() {
        let image_suffix = if has_images && !supports_images {
            "\n[tool image omitted: model does not support images]"
        } else {
            ""
        };
        return format!("{error_prefix}{trimmed}{image_suffix}");
    }
    if has_images {
        if supports_images {
            return format!("{error_prefix}(see attached image)");
        }
        return format!("{error_prefix}(image omitted: model does not support images)");
    }
    format!("{error_prefix}(no tool output)")
}

fn system_chat_message(message: &SystemMessage, index: usize) -> Option<Value> {
    let text = if index == 0 {
        get_system_message_text(message)
    } else {
        render_system_message_update(message)
    };
    (!text.is_empty()).then(|| {
        object([
            ("role", Value::from("system")),
            ("content", Value::from(sanitize_surrogates(&text))),
        ])
    })
}

fn user_message_content(
    content: &[UserContentBlock],
    had_images: bool,
    supports_images: bool,
) -> Option<Value> {
    let converted: Vec<Value> = content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Text(text) => Some(text_chunk(sanitize_surrogates(&text.text))),
            UserContentBlock::Image(image) if supports_images => Some(image_chunk(image)),
            UserContentBlock::Image(_) => None,
        })
        .collect();
    if !converted.is_empty() {
        return Some(Value::Array(converted));
    }
    if had_images && !supports_images {
        return Some(Value::from(
            "(image omitted: model does not support images)",
        ));
    }
    None
}

fn user_chat_message(message: &UserMessage, supports_images: bool) -> Option<Value> {
    match &message.content {
        crate::types::content::TextOrBlocksWithImages::Text(text) => Some(object([
            ("role", Value::from("user")),
            ("content", Value::from(sanitize_surrogates(text))),
        ])),
        crate::types::content::TextOrBlocksWithImages::Blocks(blocks) => {
            let had_images = blocks
                .iter()
                .any(|block| matches!(block, UserContentBlock::Image(_)));
            user_message_content(blocks, had_images, supports_images)
                .map(|content| object([("role", Value::from("user")), ("content", content)]))
        }
    }
}

fn thinking_chunk(thinking: &str) -> Value {
    object([
        ("type", Value::from("thinking")),
        (
            "thinking",
            Value::Array(vec![text_chunk(sanitize_surrogates(thinking))]),
        ),
    ])
}

fn tool_call_chunk(call: &ToolCall) -> Result<Value, String> {
    let arguments = crate::json::to_string(&call.arguments).map_err(|error| error.to_string())?;
    Ok(object([
        ("id", Value::from(call.id.as_str())),
        ("type", Value::from("function")),
        (
            "function",
            object([
                ("name", Value::from(call.name.as_str())),
                ("arguments", Value::from(arguments)),
            ]),
        ),
        ("index", Value::from(0)),
    ]))
}

fn assistant_parts(assistant: &AssistantMessage) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut content_parts = Vec::new();
    let mut tool_calls = Vec::new();
    for block in &assistant.content {
        match block {
            AssistantContentBlock::Text(text) => {
                if !js_trim(&text.text).is_empty() {
                    content_parts.push(text_chunk(sanitize_surrogates(&text.text)));
                }
            }
            AssistantContentBlock::Thinking(thinking) => {
                if !js_trim(&thinking.thinking).is_empty() {
                    content_parts.push(thinking_chunk(&thinking.thinking));
                }
            }
            AssistantContentBlock::ToolCall(call) => {
                tool_calls.push(tool_call_chunk(call)?);
            }
        }
    }
    Ok((content_parts, tool_calls))
}

fn assistant_chat_message(assistant: &AssistantMessage) -> Result<Option<Value>, String> {
    let (content_parts, tool_calls) = assistant_parts(assistant)?;
    if content_parts.is_empty() && tool_calls.is_empty() {
        return Ok(None);
    }
    let mut message = Map::new();
    message.insert("role".to_owned(), Value::from("assistant"));
    message.insert("prefix".to_owned(), Value::from(false));
    if !content_parts.is_empty() {
        message.insert("content".to_owned(), Value::Array(content_parts));
    }
    if !tool_calls.is_empty() {
        message.insert("toolCalls".to_owned(), Value::Array(tool_calls));
    }
    Ok(Some(Value::Object(message)))
}

fn tool_result_text(result: &ToolResultMessage, supports_images: bool) -> String {
    let text_result = result
        .content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Text(text) => Some(sanitize_surrogates(&text.text)),
            UserContentBlock::Image(_) => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let has_images = result
        .content
        .iter()
        .any(|block| matches!(block, UserContentBlock::Image(_)));
    build_tool_result_text(&text_result, has_images, supports_images, result.is_error)
}

fn tool_result_chat_message(result: &ToolResultMessage, supports_images: bool) -> Value {
    let mut content = vec![text_chunk(&tool_result_text(result, supports_images))];
    if supports_images {
        content.extend(result.content.iter().filter_map(|block| match block {
            UserContentBlock::Image(image) => Some(image_chunk(image)),
            UserContentBlock::Text(_) => None,
        }));
    }
    object([
        ("role", Value::from("tool")),
        ("toolCallId", Value::from(result.tool_call_id.as_str())),
        ("name", Value::from(result.tool_name.as_str())),
        ("content", Value::Array(content)),
    ])
}

/// `toChatMessages` — role-shaped Mistral messages, before the wire-key
/// renaming pass.
pub(super) fn to_chat_messages(
    messages: &[Message],
    supports_images: bool,
) -> Result<Vec<Value>, String> {
    let mut output = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let converted = match message {
            Message::System(system) => system_chat_message(system, index),
            Message::User(user) => user_chat_message(user, supports_images),
            Message::Assistant(assistant) => assistant_chat_message(assistant)?,
            Message::ToolResult(result) => Some(tool_result_chat_message(result, supports_images)),
        };
        if let Some(converted) = converted {
            output.push(converted);
        }
    }
    Ok(output)
}

fn map_tool_choice(choice: &Value) -> Result<Value, String> {
    if let Some(choice) = choice.as_str()
        && matches!(choice, "auto" | "none" | "any" | "required")
    {
        return Ok(Value::from(choice));
    }
    let Some(function) = choice.get("function") else {
        return Err("Cannot read properties of undefined (reading 'name')".to_owned());
    };
    if function.is_null() {
        return Err("Cannot read properties of null (reading 'name')".to_owned());
    }
    let mut out_function = Map::new();
    if let Some(name) = function.get("name") {
        out_function.insert("name".to_owned(), name.clone());
    }
    Ok(object([
        ("type", Value::from("function")),
        ("function", Value::Object(out_function)),
    ]))
}

/// `toFunctionTools`. Symbol keys do not exist in Rust's JSON representation;
/// cloning the schema therefore already performs upstream's `stripSymbolKeys`.
fn to_function_tools(
    context: &TranscriptContext,
    supports_strict_mode: bool,
) -> Result<Vec<Value>, String> {
    let tools = get_current_tools(context.messages());
    let mut output = Vec::with_capacity(tools.len());
    for tool in tools {
        let resolution = resolve_json_schema_strict_sampling(&tool, supports_strict_mode, None)
            .map_err(|error| error.to_string())?;
        let parameters =
            json_schema_tool_parameters(&tool, resolution).map_err(|error| error.to_string())?;
        let mut function = Map::new();
        function.insert("name".to_owned(), Value::from(tool.name));
        function.insert("description".to_owned(), Value::from(tool.description));
        function.insert("parameters".to_owned(), Value::Object(parameters));
        function.insert(
            "strict".to_owned(),
            Value::from(resolution.unwrap_or(false)),
        );
        output.push(object([
            ("type", Value::from("function")),
            ("function", Value::Object(function)),
        ]));
    }
    Ok(output)
}

/// `buildChatPayload`: the pre-hook camelCase payload in upstream insertion
/// order. There is deliberately no generic `...samplingParams` spread.
pub(super) fn build_chat_payload(
    model: &crate::types::model::Model,
    context: &TranscriptContext,
    messages: &[Message],
    options: &MistralOptions,
) -> Result<Map<String, Value>, String> {
    let mut payload = Map::new();
    payload.insert("model".to_owned(), Value::from(model.id.as_str()));
    payload.insert("stream".to_owned(), Value::from(true));
    payload.insert(
        "messages".to_owned(),
        Value::Array(to_chat_messages(
            messages,
            model.input.contains(&ModelInputModality::Image),
        )?),
    );

    let supports_strict_mode = model
        .compat
        .as_ref()
        .and_then(|compat| compat.get("supportsStrictMode"))
        .is_some_and(is_truthy);
    let tools = to_function_tools(context, supports_strict_mode)?;
    if !tools.is_empty() {
        payload.insert("tools".to_owned(), Value::Array(tools));
    }
    if let Some(temperature) = options.base.temperature {
        payload.insert("temperature".to_owned(), Value::from(temperature));
    }
    if let Some(max_tokens) = options.base.max_tokens {
        payload.insert("maxTokens".to_owned(), Value::from(max_tokens));
    }
    if let Some(tool_choice) = options
        .tool_choice
        .as_ref()
        .filter(|choice| is_truthy(choice))
    {
        payload.insert("toolChoice".to_owned(), map_tool_choice(tool_choice)?);
    }
    if options.prompt_mode.is_some() {
        payload.insert("promptMode".to_owned(), Value::from("reasoning"));
    }
    if let Some(effort) = &options.reasoning_effort {
        payload.insert("reasoningEffort".to_owned(), Value::from(effort.as_str()));
    }
    if options.base.cache_retention != Some(crate::options::CacheRetention::None)
        && let Some(session_id) = options
            .base
            .session_id
            .as_deref()
            .filter(|session_id| !session_id.is_empty())
    {
        payload.insert("promptCacheKey".to_owned(), Value::from(session_id));
    }
    Ok(payload)
}

fn spread_value(value: &Value) -> Map<String, Value> {
    let mut output = Map::new();
    match value {
        Value::Object(object) => {
            for (key, entry) in crate::json::js_entries(object) {
                output.insert(key.clone(), entry.clone());
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                output.insert(index.to_string(), item.clone());
            }
        }
        Value::String(text) => {
            for (index, character) in text.chars().enumerate() {
                output.insert(index.to_string(), Value::from(character.to_string()));
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    output
}

/// JavaScript assigns the target before deleting the source. Removing the
/// source first and then inserting has the same resulting key order: a new
/// target goes to the end, while an existing target keeps its position.
fn remap_key(object: &mut Map<String, Value>, source: &str, target: &str) {
    if let Some(value) = object.shift_remove(source) {
        object.insert(target.to_owned(), value);
    }
}

fn wire_content_chunk(chunk: &Value) -> Value {
    let mut wire = spread_value(chunk);
    remap_key(&mut wire, "imageUrl", "image_url");
    remap_key(&mut wire, "documentUrl", "document_url");
    remap_key(&mut wire, "documentName", "document_name");
    remap_key(&mut wire, "fileId", "file_id");
    remap_key(&mut wire, "referenceIds", "reference_ids");
    remap_key(&mut wire, "inputAudio", "input_audio");
    Value::Object(wire)
}

fn wire_message(message: &Value) -> Result<Value, String> {
    let mut wire = spread_value(message);
    remap_key(&mut wire, "toolCalls", "tool_calls");
    remap_key(&mut wire, "toolCallId", "tool_call_id");
    if message.is_null() {
        return Err("Cannot read properties of null (reading 'content')".to_owned());
    }
    if let Some(content) = message.get("content").and_then(Value::as_array) {
        wire.insert(
            "content".to_owned(),
            Value::Array(content.iter().map(wire_content_chunk).collect()),
        );
    }
    Ok(Value::Object(wire))
}

fn original_messages(payload: &Value) -> Result<&[Value], String> {
    if payload.is_null() {
        return Err("Cannot read properties of null (reading 'messages')".to_owned());
    }
    let Some(messages) = payload.get("messages") else {
        return Err("Cannot read properties of undefined (reading 'map')".to_owned());
    };
    if messages.is_null() {
        return Err("Cannot read properties of null (reading 'map')".to_owned());
    }
    messages
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "payload.messages.map is not a function".to_owned())
}

/// `toMistralWirePayload`: convert camelCase keys through ordered renames,
/// preserving every unknown key and its position.
pub(super) fn to_mistral_wire_payload(payload: &Value) -> Result<Map<String, Value>, String> {
    let messages = original_messages(payload)?;
    let mut wire = spread_value(payload);
    for (source, target) in [
        ("topP", "top_p"),
        ("maxTokens", "max_tokens"),
        ("randomSeed", "random_seed"),
        ("responseFormat", "response_format"),
        ("toolChoice", "tool_choice"),
        ("presencePenalty", "presence_penalty"),
        ("frequencyPenalty", "frequency_penalty"),
        ("parallelToolCalls", "parallel_tool_calls"),
        ("reasoningEffort", "reasoning_effort"),
        ("promptMode", "prompt_mode"),
        ("promptCacheKey", "prompt_cache_key"),
        ("safePrompt", "safe_prompt"),
    ] {
        remap_key(&mut wire, source, target);
    }

    let mut wire_messages = Vec::with_capacity(messages.len());
    for message in messages {
        wire_messages.push(wire_message(message)?);
    }
    wire.insert("messages".to_owned(), Value::Array(wire_messages));

    if let Some(Value::Object(response_format)) = wire.get("response_format").cloned() {
        let mut response_format = response_format;
        remap_key(&mut response_format, "jsonSchema", "json_schema");
        if let Some(Value::Object(json_schema)) = response_format.get("json_schema").cloned() {
            let mut json_schema = json_schema;
            remap_key(&mut json_schema, "schemaDefinition", "schema");
            response_format.insert("json_schema".to_owned(), Value::Object(json_schema));
        }
        wire.insert("response_format".to_owned(), Value::Object(response_format));
    }
    Ok(wire)
}
