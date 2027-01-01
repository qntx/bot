// Ported from earendil-works/pi packages/ai/src/types.ts (MIT).
//! Wire events of one assistant response and their serde shapes.
//!
//! `partial` and the terminal message payloads of the upstream events are
//! not carried: the consumer's accumulator owns the live message and
//! `AssistantStream::result()` yields it.

use serde::{Deserialize, Serialize};

use crate::types::content::{StopReason, ToolCall};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
/// One wire event of an assistant response stream.
#[non_exhaustive]
pub enum AssistantMessageEvent {
    /// The response has started.
    #[serde(rename = "start")]
    Start,
    /// A text block opened at `content_index`.
    #[serde(rename = "text_start")]
    TextStart {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    /// `delta` was appended to the open text block.
    #[serde(rename = "text_delta")]
    TextDelta {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Text appended to the block.
        delta: String,
    },
    /// The text block closed; `content` is the authoritative text.
    #[serde(rename = "text_end")]
    TextEnd {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// The block's complete text (signatures travel on the block, not here).
        content: String,
    },
    /// A thinking block opened at `content_index`.
    #[serde(rename = "thinking_start")]
    ThinkingStart {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    /// `delta` was appended to the open thinking block.
    #[serde(rename = "thinking_delta")]
    ThinkingDelta {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Thinking text appended to the block.
        delta: String,
    },
    /// The thinking block closed; `content` is the authoritative text.
    #[serde(rename = "thinking_end")]
    ThinkingEnd {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// The block's complete thinking text.
        content: String,
    },
    /// A tool-call block opened at `content_index`; the call's id, name and
    /// initial arguments arrive on the block through `partial()` only.
    #[serde(rename = "toolcall_start")]
    ToolcallStart {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
    },
    /// `delta` was appended to the open tool-call's argument text.
    #[serde(rename = "toolcall_delta")]
    ToolcallDelta {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// Argument text appended.
        delta: String,
    },
    /// The tool call closed; `tool_call` is the authoritative block.
    #[serde(rename = "toolcall_end")]
    ToolcallEnd {
        /// Index into `message.content`.
        #[serde(rename = "contentIndex")]
        content_index: usize,
        /// The complete tool call, including `argumentsError` when the
        /// argument text was malformed.
        #[serde(rename = "toolCall", serialize_with = "serialize_tool_call")]
        tool_call: ToolCall,
    },
    /// The response finished normally.
    #[serde(rename = "done")]
    Done {
        /// Why the turn ended.
        reason: DoneReason,
    },
    /// The response failed (or was aborted).
    #[serde(rename = "error")]
    Error {
        /// Why the turn ended.
        reason: ErrorReason,
        /// The error text; upstream carries it inside the message payload.
        #[serde(rename = "errorMessage")]
        error_message: String,
    },
}

/// Wire shape: `toolCall` is a content block and carries its `type` tag.
pub(crate) fn serialize_tool_call<S: serde::Serializer>(
    call: &ToolCall,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct TaggedToolCall<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        id: &'a str,
        name: &'a str,
        arguments: &'a serde_json::Map<String, serde_json::Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        thought_signature: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        arguments_error: Option<&'a str>,
    }

    let ToolCall {
        id,
        name,
        arguments,
        thought_signature,
        namespace,
        arguments_error,
    } = call;
    TaggedToolCall {
        kind: "toolCall",
        id,
        name,
        arguments,
        thought_signature: thought_signature.as_deref(),
        namespace: namespace.as_deref(),
        arguments_error: arguments_error.as_deref(),
    }
    .serialize(serializer)
}

/// Reasons a response finished normally (`stop`, `length`, `toolUse`,
/// `deferred`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[non_exhaustive]
pub enum DoneReason {
    /// Model finished its turn.
    #[serde(rename = "stop")]
    Stop,
    /// Output hit a length limit.
    #[serde(rename = "length")]
    Length,
    /// Model wants to run a tool.
    #[serde(rename = "toolUse")]
    ToolUse,
    /// Turn continues later (deferred tools).
    #[serde(rename = "deferred")]
    Deferred,
}

/// Reasons a response failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[non_exhaustive]
pub enum ErrorReason {
    /// The caller aborted.
    #[serde(rename = "aborted")]
    Aborted,
    /// The provider raised an error.
    #[serde(rename = "error")]
    Error,
}

impl From<DoneReason> for StopReason {
    fn from(reason: DoneReason) -> Self {
        match reason {
            DoneReason::Stop => Self::Stop,
            DoneReason::Length => Self::Length,
            DoneReason::ToolUse => Self::ToolUse,
            DoneReason::Deferred => Self::Deferred,
        }
    }
}

impl From<ErrorReason> for StopReason {
    fn from(reason: ErrorReason) -> Self {
        match reason {
            ErrorReason::Aborted => Self::Aborted,
            ErrorReason::Error => Self::Error,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use serde::ser::{Impossible, SerializeSeq, SerializeStruct};
    use serde::{Serialize, Serializer};

    use super::*;

    #[derive(Debug)]
    pub(crate) struct TestError(pub(crate) String);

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

    /// Rejects `serialize_map` so tests prove tagged values serialize directly
    /// as structs rather than round-tripping through `serde_json::Value`.
    pub(crate) struct StructOnlySerializer {
        pub(crate) allow_seq: bool,
        pub(crate) fail_on_struct: bool,
    }

    pub(crate) struct FieldRecorder {
        fields: Vec<&'static str>,
    }

    impl SerializeStruct for FieldRecorder {
        type Ok = Vec<Vec<&'static str>>;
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
            Ok(vec![self.fields])
        }
    }

    pub(crate) struct SeqRecorder {
        fail_on_struct: bool,
        elements: Vec<Vec<&'static str>>,
    }

    impl SerializeSeq for SeqRecorder {
        type Ok = Vec<Vec<&'static str>>;
        type Error = TestError;

        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), Self::Error> {
            let nested = value.serialize(StructOnlySerializer {
                allow_seq: false,
                fail_on_struct: self.fail_on_struct,
            })?;
            self.elements.extend(nested);
            Ok(())
        }

        fn end(self) -> Result<Self::Ok, Self::Error> {
            Ok(self.elements)
        }
    }

    macro_rules! reject_scalar {
        ($($method:ident($ty:ty)),* $(,)?) => {
            $(fn $method(self, _v: $ty) -> Result<Self::Ok, Self::Error> {
                Err(TestError(String::from("unexpected value")))
            })*
        };
    }

    impl Serializer for StructOnlySerializer {
        type Ok = Vec<Vec<&'static str>>;
        type Error = TestError;
        type SerializeSeq = SeqRecorder;
        type SerializeTuple = Impossible<Self::Ok, Self::Error>;
        type SerializeTupleStruct = Impossible<Self::Ok, Self::Error>;
        type SerializeTupleVariant = Impossible<Self::Ok, Self::Error>;
        type SerializeMap = Impossible<Self::Ok, Self::Error>;
        type SerializeStruct = FieldRecorder;
        type SerializeStructVariant = Impossible<Self::Ok, Self::Error>;

        reject_scalar!(
            serialize_bool(bool),
            serialize_i8(i8),
            serialize_i16(i16),
            serialize_i32(i32),
            serialize_i64(i64),
            serialize_u8(u8),
            serialize_u16(u16),
            serialize_u32(u32),
            serialize_u64(u64),
            serialize_f32(f32),
            serialize_f64(f64),
            serialize_char(char),
            serialize_str(&str),
            serialize_bytes(&[u8]),
        );

        fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected none")))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected some")))
        }
        fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected unit")))
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected unit_struct")))
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected unit_variant")))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _v: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected newtype_struct")))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _v: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(TestError(String::from("unexpected newtype_variant")))
        }
        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            if !self.allow_seq {
                return Err(TestError(String::from("unexpected seq")));
            }
            Ok(SeqRecorder {
                fail_on_struct: self.fail_on_struct,
                elements: Vec::new(),
            })
        }
        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
            Err(TestError(String::from("unexpected tuple")))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            Err(TestError(String::from("unexpected tuple_struct")))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            Err(TestError(String::from("unexpected tuple_variant")))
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
            Err(TestError(String::from("unexpected struct_variant")))
        }
    }

    #[test]
    fn serialize_tool_call_writes_type_first_directly() {
        let mut args = serde_json::Map::new();
        args.insert(String::from("path"), serde_json::Value::from("a.rs"));
        let call = ToolCall {
            id: String::from("c1"),
            name: String::from("read"),
            arguments: args,
            thought_signature: Some(String::from("sig")),
            namespace: None,
            arguments_error: Some(String::from("bad")),
        };
        let fields = serialize_tool_call(
            &call,
            StructOnlySerializer {
                allow_seq: false,
                fail_on_struct: false,
            },
        )
        .expect("should serialize as a struct directly");
        assert_eq!(
            fields,
            vec![vec![
                "type",
                "id",
                "name",
                "arguments",
                "thoughtSignature",
                "argumentsError",
            ]]
        );

        let err = serialize_tool_call(
            &call,
            StructOnlySerializer {
                allow_seq: false,
                fail_on_struct: true,
            },
        );
        assert!(err.is_err(), "serializer errors must propagate");

        let event = AssistantMessageEvent::ToolcallEnd {
            content_index: 0,
            tool_call: call,
        };
        let wire = crate::json::to_string(&event).expect("wire json");
        assert!(
            wire.contains(r#""toolCall":{"type":"toolCall","id":"c1","name":"read""#),
            "wire order: {wire}"
        );
    }
}
