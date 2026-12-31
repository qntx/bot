// Ported from earendil-works/pi packages/ai/src/api/google-interactions.ts (MIT).
use serde_json::{Map, Value};

use super::GoogleInteractionsOptions;
use crate::api::constrained_sampling::json_schema_tool_parameters;
use crate::text::{get_system_message_text, js_trim, sanitize_surrogates};
use crate::transcript::{
    TranscriptContext, collapse_system_messages, get_current_tools, get_initial_system_message,
    without_initial_system_message,
};
use crate::types::content::{AssistantContentBlock, UserContentBlock};
use crate::types::message::Message;
use crate::types::model::Model;

/// `buildRequest`: system instruction, tools, generation config and
/// converted transcript in upstream key order.
pub(super) fn build_request(
    model: &Model,
    context: &TranscriptContext,
    options: &GoogleInteractionsOptions,
) -> Result<Value, String> {
    let normalized = collapse_system_messages(context);
    let messages = normalized.messages();
    let system_instruction =
        get_initial_system_message(messages).map_or_default(get_system_message_text);
    let tools = get_current_tools(messages);
    let mut request = Map::new();
    request.insert("model".into(), Value::from(model.id.clone()));
    request.insert("store".into(), Value::from(false));
    request.insert("stream".into(), Value::from(true));
    if !system_instruction.is_empty() {
        request.insert(
            "system_instruction".into(),
            Value::from(sanitize_surrogates(&system_instruction)),
        );
    }
    if !tools.is_empty() {
        let mut converted = Vec::with_capacity(tools.len());
        for tool in &tools {
            let parameters = json_schema_tool_parameters(tool, Some(false))
                .map_err(|error| error.to_string())?;
            let mut declaration = Map::new();
            declaration.insert("type".into(), Value::from("function"));
            declaration.insert("name".into(), Value::from(tool.name.clone()));
            declaration.insert("description".into(), Value::from(tool.description.clone()));
            declaration.insert("parameters".into(), Value::Object(parameters));
            converted.push(Value::Object(declaration));
        }
        request.insert("tools".into(), Value::Array(converted));
    }
    let generation_config = generation_config(options, !tools.is_empty());
    if !generation_config.is_empty() {
        request.insert("generation_config".into(), Value::Object(generation_config));
    }
    request.insert(
        "input".into(),
        Value::Array(convert_messages(model, &normalized)),
    );
    Ok(Value::Object(request))
}

fn generation_config(options: &GoogleInteractionsOptions, has_tools: bool) -> Map<String, Value> {
    let mut config = Map::new();
    if let Some(level) = options.thinking_level {
        config.insert("thinking_level".into(), serde_json::json!(level));
        config.insert("thinking_summaries".into(), Value::from("auto"));
    }
    if let Some(max_tokens) = options.base.max_tokens {
        config.insert("max_output_tokens".into(), Value::from(max_tokens));
    }
    if has_tools && let Some(choice) = options.tool_choice {
        config.insert("tool_choice".into(), serde_json::json!(choice));
    }
    config
}

/// Signature value Google documents for replaying function calls the model
/// did not sign.
const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// Convert the transcript to Interactions steps. Signed thought steps are
/// kept only for the same model by `transformMessages`.
fn convert_messages(model: &Model, context: &TranscriptContext) -> Vec<Value> {
    let messages = crate::transform::transform_messages(
        without_initial_system_message(context.messages()),
        model,
        None,
    );
    let mut steps = Vec::new();
    for message in messages {
        match message {
            Message::User(message) => {
                let content = match &message.content {
                    crate::types::content::TextOrBlocksWithImages::Text(text) => {
                        vec![text_content(text)]
                    }
                    crate::types::content::TextOrBlocksWithImages::Blocks(blocks) => {
                        blocks.iter().map(convert_content).collect()
                    }
                };
                if !content.is_empty() {
                    let mut step = Map::new();
                    step.insert("type".into(), Value::from("user_input"));
                    step.insert("content".into(), Value::Array(content));
                    steps.push(Value::Object(step));
                }
            }
            Message::Assistant(message) => {
                convert_assistant(&message.content, &mut steps);
            }
            Message::ToolResult(message) => {
                let result = convert_tool_result_content(&message.content);
                let mut step = Map::new();
                step.insert("type".into(), Value::from("function_result"));
                step.insert("call_id".into(), Value::from(message.tool_call_id));
                step.insert("name".into(), Value::from(message.tool_name));
                step.insert("result".into(), result);
                if message.is_error {
                    step.insert("is_error".into(), Value::from(true));
                }
                steps.push(Value::Object(step));
            }
            Message::System(_) => {}
        }
    }
    steps
}

fn convert_tool_result_content(content: &[UserContentBlock]) -> Value {
    let images: Vec<_> = content
        .iter()
        .filter(|block| matches!(block, UserContentBlock::Image(_)))
        .collect();
    let text = content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Text(text) => Some(text.text.as_str()),
            UserContentBlock::Image(_) => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    if images.is_empty() {
        return Value::from(sanitize_surrogates(&text));
    }
    let mut parts = Vec::new();
    if !text.is_empty() {
        parts.push(text_content(&text));
    }
    for image in images {
        parts.push(convert_content(image));
    }
    Value::Array(parts)
}

fn convert_assistant(content: &[AssistantContentBlock], steps: &mut Vec<Value>) {
    let mut signed = false;
    for block in content {
        match block {
            AssistantContentBlock::Thinking(thinking) => {
                let mut step = Map::new();
                step.insert("type".into(), Value::from("thought"));
                if let Some(signature) = &thinking.thinking_signature
                    && !signature.is_empty()
                {
                    signed = true;
                    step.insert("signature".into(), Value::from(signature.clone()));
                }
                if !js_trim(&thinking.thinking).is_empty() {
                    step.insert(
                        "summary".into(),
                        Value::Array(vec![text_content(&thinking.thinking)]),
                    );
                }
                steps.push(Value::Object(step));
            }
            AssistantContentBlock::Text(text) => {
                if text.text.is_empty() {
                    continue;
                }
                let text_value = text_content(&text.text);
                push_model_output_text(steps, text_value);
            }
            AssistantContentBlock::ToolCall(call) => {
                if !signed {
                    let mut thought = Map::new();
                    thought.insert("type".into(), Value::from("thought"));
                    thought.insert("signature".into(), Value::from(SKIP_THOUGHT_SIGNATURE));
                    steps.push(Value::Object(thought));
                    signed = true;
                }
                let mut step = Map::new();
                step.insert("type".into(), Value::from("function_call"));
                step.insert("id".into(), Value::from(call.id.clone()));
                step.insert("name".into(), Value::from(call.name.clone()));
                step.insert("arguments".into(), Value::Object(call.arguments.clone()));
                steps.push(Value::Object(step));
            }
        }
    }
}

fn push_model_output_text(steps: &mut Vec<Value>, text_value: Value) {
    let previous_items = steps
        .last_mut()
        .and_then(Value::as_object_mut)
        .filter(|previous| previous.get("type").and_then(Value::as_str) == Some("model_output"))
        .and_then(|previous| previous.get_mut("content"))
        .and_then(Value::as_array_mut);
    if let Some(items) = previous_items {
        items.push(text_value);
        return;
    }
    let mut step = Map::new();
    step.insert("type".into(), Value::from("model_output"));
    step.insert("content".into(), Value::Array(vec![text_value]));
    steps.push(Value::Object(step));
}

fn text_content(text: &str) -> Value {
    let mut object = Map::new();
    object.insert("type".into(), Value::from("text"));
    object.insert("text".into(), Value::from(sanitize_surrogates(text)));
    Value::Object(object)
}

fn convert_content(content: &UserContentBlock) -> Value {
    match content {
        UserContentBlock::Text(text) => text_content(&text.text),
        UserContentBlock::Image(image) => {
            let mut object = Map::new();
            object.insert("type".into(), Value::from("image"));
            object.insert("mime_type".into(), Value::from(image.mime_type.clone()));
            object.insert("data".into(), Value::from(image.data.clone()));
            Value::Object(object)
        }
    }
}
