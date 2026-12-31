// Ported from earendil-works/pi packages/ai/src/api/transform-messages.ts (MIT).
//! Cross-model message transformation: upstream
//! `api/transform-messages.ts`.
//!
//! Lives at `src/transform.rs` rather than `src/api/` while no provider
//! adapters exist yet; it is pure transcript logic and later API modules
//! will import it from here.

use std::collections::{BTreeMap, BTreeSet};

use crate::types::content::{
    AssistantContentBlock, ImageContent, StopReason, TextContent, UserContentBlock,
};
use crate::types::message::{AssistantMessage, Message, ToolResultMessage};
use crate::types::model::{Model, ModelInputModality};

/// `(id, model, source) -> normalized id` — the upstream
/// `normalizeToolCallId` hook.
pub type NormalizeToolCallId<'a> = &'a dyn Fn(&str, &Model, &AssistantMessage) -> String;

const NON_VISION_USER_IMAGE_PLACEHOLDER: &str = "(image omitted: model does not support images)";
const NON_VISION_TOOL_IMAGE_PLACEHOLDER: &str =
    "(tool image omitted: model does not support images)";
const ERROR_TOOL_IMAGE_PLACEHOLDER: &str = "(image attached after the tool results)";

/// `SplitErrorToolResult`: an error tool result split into a text-only
/// result and the images to send after the tool results.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitErrorToolResult {
    /// The result content with each run of images replaced by a note.
    pub content: Vec<UserContentBlock>,
    /// Text naming the tool call, sent before `images`.
    pub caption: String,
    /// The extracted images (serialized with the `image` block type tag).
    #[serde(serialize_with = "serialize_images")]
    pub images: Vec<ImageContent>,
}

/// `splitErrorToolResultImages`: split the images out of an error tool
/// result for APIs that reject images in error results. `None` for results
/// that need no split.
#[must_use]
pub fn split_error_tool_result_images(msg: &ToolResultMessage) -> Option<SplitErrorToolResult> {
    if !msg.is_error {
        return None;
    }
    let images: Vec<ImageContent> = msg
        .content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Image(image) => Some(image.clone()),
            UserContentBlock::Text(_) => None,
        })
        .collect();
    if images.is_empty() {
        return None;
    }
    Some(SplitErrorToolResult {
        content: replace_images_with_placeholder(&msg.content, ERROR_TOOL_IMAGE_PLACEHOLDER),
        caption: format!(
            "Images from the error result of tool call {} ({}):",
            msg.tool_call_id, msg.tool_name
        ),
        images,
    })
}

fn replace_images_with_placeholder(
    content: &[UserContentBlock],
    placeholder: &str,
) -> Vec<UserContentBlock> {
    let mut result = Vec::new();
    let mut previous_was_placeholder = false;
    for block in content {
        match block {
            UserContentBlock::Image(_) => {
                if !previous_was_placeholder {
                    result.push(UserContentBlock::Text(TextContent {
                        text: placeholder.to_owned(),
                        text_signature: None,
                    }));
                }
                previous_was_placeholder = true;
            }
            UserContentBlock::Text(text) => {
                result.push(block.clone());
                previous_was_placeholder = text.text == placeholder;
            }
        }
    }
    result
}

fn downgrade_unsupported_images(messages: Vec<Message>, model: &Model) -> Vec<Message> {
    if model.input.contains(&ModelInputModality::Image) {
        return messages;
    }
    messages
        .into_iter()
        .map(|mut msg| {
            match &mut msg {
                Message::User(user) => {
                    if let crate::types::content::TextOrBlocksWithImages::Blocks(blocks) =
                        &mut user.content
                    {
                        *blocks = replace_images_with_placeholder(
                            blocks,
                            NON_VISION_USER_IMAGE_PLACEHOLDER,
                        );
                    }
                }
                Message::ToolResult(result) => {
                    result.content = replace_images_with_placeholder(
                        &result.content,
                        NON_VISION_TOOL_IMAGE_PLACEHOLDER,
                    );
                }
                Message::System(_) | Message::Assistant(_) => {}
            }
            msg
        })
        .collect()
}

/// `transformMessages`: downgrade unsupported images, drop other models'
/// thinking, normalize tool call ids, and insert synthetic results for
/// orphaned tool calls.
///
/// `normalize_tool_call_id` is called as `(id, model, source)` like
/// upstream.
#[must_use]
pub fn transform_messages(
    messages: &[Message],
    model: &Model,
    normalize_tool_call_id: Option<NormalizeToolCallId<'_>>,
) -> Vec<Message> {
    let mut tool_call_id_map: BTreeMap<String, String> = BTreeMap::new();
    // Normalize null/undefined content from untyped callers: our `Message`
    // cannot carry missing content, so this pass is a no-op by construction.
    let normalized = messages.to_vec();
    let image_aware = downgrade_unsupported_images(normalized, model);

    let transformed: Vec<Message> = image_aware
        .into_iter()
        .map(|mut msg| {
            if let Message::ToolResult(tool_result) = &mut msg
                && let Some(mapped_id) = tool_call_id_map.get(&tool_result.tool_call_id)
                && mapped_id != &tool_result.tool_call_id
            {
                tool_result.tool_call_id.clone_from(mapped_id);
            }
            if let Message::Assistant(assistant) = &mut msg {
                let same_model = is_same_model(assistant, model);
                let mut content = Vec::with_capacity(assistant.content.len());
                for block in &assistant.content {
                    transform_block(
                        block,
                        assistant,
                        model,
                        same_model,
                        normalize_tool_call_id,
                        &mut tool_call_id_map,
                        &mut content,
                    );
                }
                assistant.content = content;
            }
            msg
        })
        .collect();

    // Second pass: synthetic empty tool results for orphaned tool calls.
    let mut result = Vec::with_capacity(transformed.len());
    let mut pending_tool_calls: Vec<crate::types::content::ToolCall> = Vec::new();
    let mut existing_result_ids: BTreeSet<String> = BTreeSet::new();
    // System messages are transparent to tool-call accounting: one that
    // lands between a call and its results is emitted after the results so
    // it never causes a duplicate result for a call answered later.
    let mut held_system_messages = Vec::new();
    let close_pending = |out: &mut Vec<Message>,
                         pending: &mut Vec<crate::types::content::ToolCall>,
                         existing: &mut BTreeSet<String>,
                         held: &mut Vec<Message>| {
        for call in pending.drain(..) {
            if !existing.contains(&call.id) {
                out.push(Message::ToolResult(ToolResultMessage {
                    tool_call_id: call.id,
                    tool_name: call.name,
                    content: vec![UserContentBlock::Text(TextContent {
                        text: "No result provided".to_owned(),
                        text_signature: None,
                    })],
                    details: None,
                    usage: None,
                    nested_calls: None,
                    is_error: true,
                    timestamp: crate::stream::accumulator::wall_ms(),
                    duration_ms: None,
                }));
            }
        }
        existing.clear();
        out.append(held);
    };

    for msg in transformed {
        match &msg {
            Message::Assistant(assistant) => {
                close_pending(
                    &mut result,
                    &mut pending_tool_calls,
                    &mut existing_result_ids,
                    &mut held_system_messages,
                );
                if matches!(
                    assistant.stop_reason,
                    StopReason::Error | StopReason::Aborted
                ) {
                    continue;
                }
                let tool_calls: Vec<crate::types::content::ToolCall> = assistant
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        AssistantContentBlock::ToolCall(call) => Some(call.clone()),
                        _ => None,
                    })
                    .collect();
                if !tool_calls.is_empty() {
                    pending_tool_calls = tool_calls;
                    existing_result_ids.clear();
                }
                result.push(msg);
            }
            Message::ToolResult(tool_result) => {
                existing_result_ids.insert(tool_result.tool_call_id.clone());
                result.push(msg);
            }
            Message::System(_) => {
                if pending_tool_calls.is_empty() {
                    result.push(msg);
                } else {
                    held_system_messages.push(msg);
                }
            }
            Message::User(_) => {
                close_pending(
                    &mut result,
                    &mut pending_tool_calls,
                    &mut existing_result_ids,
                    &mut held_system_messages,
                );
                result.push(msg);
            }
        }
    }
    close_pending(
        &mut result,
        &mut pending_tool_calls,
        &mut existing_result_ids,
        &mut held_system_messages,
    );
    result
}

fn is_same_model(assistant: &AssistantMessage, model: &Model) -> bool {
    assistant.provider == model.provider
        && assistant.api == model.api
        && assistant.model.eq(&model.id)
}

/// First-pass per-block transformation of one assistant message.
fn transform_block(
    block: &AssistantContentBlock,
    assistant: &AssistantMessage,
    model: &Model,
    is_same_model: bool,
    normalize_tool_call_id: Option<NormalizeToolCallId<'_>>,
    tool_call_id_map: &mut BTreeMap<String, String>,
    content: &mut Vec<AssistantContentBlock>,
) {
    match block {
        AssistantContentBlock::Thinking(thinking) => {
            // Thinking from another model is dropped; signatures and
            // encrypted reasoning are only valid for the model that
            // produced them. Keep redacted and signed blocks even when the
            // thinking text is empty.
            if !is_same_model {
                return;
            }
            let signed = thinking.redacted.is_some() || thinking.thinking_signature.is_some();
            if !signed && crate::text::js_trim(&thinking.thinking).is_empty() {
                return;
            }
            content.push(block.clone());
        }
        AssistantContentBlock::Text(text) => {
            if is_same_model {
                content.push(block.clone());
            } else {
                content.push(AssistantContentBlock::Text(TextContent {
                    text: text.text.clone(),
                    text_signature: None,
                }));
            }
        }
        AssistantContentBlock::ToolCall(tool_call) => {
            let mut normalized = tool_call.clone();
            if !is_same_model {
                normalized.thought_signature = None;
                if let Some(normalize) = normalize_tool_call_id {
                    normalize_tool_call_id_for_model(
                        tool_call,
                        assistant,
                        model,
                        normalize,
                        tool_call_id_map,
                        &mut normalized,
                    );
                }
            }
            content.push(AssistantContentBlock::ToolCall(normalized));
        }
    }
}

/// Cross-model tool call id normalization (`normalize_tool_call_id` hook).
fn normalize_tool_call_id_for_model(
    tool_call: &crate::types::content::ToolCall,
    assistant: &AssistantMessage,
    model: &Model,
    normalize: NormalizeToolCallId<'_>,
    tool_call_id_map: &mut BTreeMap<String, String>,
    normalized: &mut crate::types::content::ToolCall,
) {
    let normalized_id = normalize(&tool_call.id, model, assistant);
    if normalized_id != tool_call.id {
        tool_call_id_map.insert(tool_call.id.clone(), normalized_id.clone());
        normalized.id = normalized_id;
    }
}

/// Wire shape: image blocks carry their `type` tag.
fn serialize_images<S: serde::Serializer>(
    images: &[ImageContent],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct TaggedImage<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        data: &'a str,
        mime_type: &'a str,
    }

    serializer.collect_seq(
        images
            .iter()
            .map(|ImageContent { data, mime_type }| TaggedImage {
                kind: "image",
                data,
                mime_type,
            }),
    )
}

#[cfg(test)]
mod tests {
    use serde::ser::{Impossible, SerializeSeq, SerializeStruct};
    use serde::{Serialize, Serializer};

    use super::*;

    #[derive(Debug)]
    struct TestError(String);

    impl std::fmt::Display for TestError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for TestError {}

    impl serde::ser::Error for TestError {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct SeqOfStructsSerializer {
        fail_on_struct: bool,
    }

    struct SeqRecorder {
        fail_on_struct: bool,
        elements: Vec<Vec<&'static str>>,
    }

    impl SerializeSeq for SeqRecorder {
        type Ok = Vec<Vec<&'static str>>;
        type Error = TestError;

        fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
            let fields = value.serialize(ElemSerializer {
                fail_on_struct: self.fail_on_struct,
            })?;
            self.elements.push(fields);
            Ok(())
        }

        fn end(self) -> Result<Self::Ok, Self::Error> {
            Ok(self.elements)
        }
    }

    struct ElemSerializer {
        fail_on_struct: bool,
    }

    struct FieldRecorder {
        fields: Vec<&'static str>,
    }

    impl SerializeStruct for FieldRecorder {
        type Ok = Vec<&'static str>;
        type Error = TestError;

        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            _value: &T,
        ) -> Result<(), Self::Error> {
            self.fields.push(key);
            Ok(())
        }

        fn end(self) -> Result<Self::Ok, Self::Error> {
            Ok(self.fields)
        }
    }

    impl Serializer for SeqOfStructsSerializer {
        type Ok = Vec<Vec<&'static str>>;
        type Error = TestError;
        type SerializeSeq = SeqRecorder;
        type SerializeTuple = Impossible<Self::Ok, Self::Error>;
        type SerializeTupleStruct = Impossible<Self::Ok, Self::Error>;
        type SerializeTupleVariant = Impossible<Self::Ok, Self::Error>;
        type SerializeMap = Impossible<Self::Ok, Self::Error>;
        type SerializeStruct = Impossible<Self::Ok, Self::Error>;
        type SerializeStructVariant = Impossible<Self::Ok, Self::Error>;

        fn serialize_bool(self, _v: bool) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i8(self, _v: i8) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i16(self, _v: i16) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i32(self, _v: i32) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i64(self, _v: i64) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u8(self, _v: u8) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u16(self, _v: u16) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u32(self, _v: u32) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u64(self, _v: u64) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_f32(self, _v: f32) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_f64(self, _v: f64) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_char(self, _v: char) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_str(self, _v: &str) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_bytes(self, _v: &[u8]) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _v: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _v: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            Ok(SeqRecorder {
                fail_on_struct: self.fail_on_struct,
                elements: Vec::new(),
            })
        }
        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            Err(TestError(String::from("unexpected map")))
        }
        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
    }

    impl Serializer for ElemSerializer {
        type Ok = Vec<&'static str>;
        type Error = TestError;
        type SerializeSeq = Impossible<Self::Ok, Self::Error>;
        type SerializeTuple = Impossible<Self::Ok, Self::Error>;
        type SerializeTupleStruct = Impossible<Self::Ok, Self::Error>;
        type SerializeTupleVariant = Impossible<Self::Ok, Self::Error>;
        type SerializeMap = Impossible<Self::Ok, Self::Error>;
        type SerializeStruct = FieldRecorder;
        type SerializeStructVariant = Impossible<Self::Ok, Self::Error>;

        fn serialize_bool(self, _v: bool) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i8(self, _v: i8) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i16(self, _v: i16) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i32(self, _v: i32) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_i64(self, _v: i64) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u8(self, _v: u8) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u16(self, _v: u16) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u32(self, _v: u32) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_u64(self, _v: u64) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_f32(self, _v: f32) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_f64(self, _v: f64) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_char(self, _v: char) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_str(self, _v: &str) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_bytes(self, _v: &[u8]) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _v: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _v: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            Err(TestError(String::from(
                "expected direct struct serialization, not map",
            )))
        }
        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            if self.fail_on_struct {
                return Err(TestError(String::from("forced error")));
            }
            Ok(FieldRecorder { fields: Vec::new() })
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            Err(TestError(String::from("unexpected")))
        }
    }

    #[test]
    fn serialize_images_writes_type_first_directly() {
        let images = vec![ImageContent {
            data: String::from("abc"),
            mime_type: String::from("image/png"),
        }];
        let fields = serialize_images(&images, SeqOfStructsSerializer { fail_on_struct: false })
            .expect("should serialize image as a struct directly");
        assert_eq!(fields, vec![vec!["type", "data", "mimeType"]]);

        let err = serialize_images(&images, SeqOfStructsSerializer { fail_on_struct: true });
        assert!(err.is_err(), "serializer errors must propagate");

        let split = SplitErrorToolResult {
            content: Vec::new(),
            caption: String::from("cap"),
            images,
        };
        let wire = crate::json::to_string(&split).expect("wire json");
        assert!(
            wire.contains(r#""images":[{"type":"image","data":"abc","mimeType":"image/png"}]"#),
            "wire order: {wire}"
        );
    }
}
