// Ported from earendil-works/pi packages/agent/src/types.ts (MIT).
//! Agent transcript messages, including raw application-defined roles.

use ovo_ai::types::message::{
    AssistantMessage, Message, SystemMessage, ToolResultMessage, UserMessage,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// An application/extension message preserved as raw JSON.
///
/// The invariant is a string `role` other than `system`, `user`,
/// `assistant`, or `toolResult`.
#[allow(
    clippy::derive_partial_eq_without_eq,
    reason = "serde_json::Value cannot implement Eq because JSON numbers may be fractional"
)]
#[derive(Clone, Debug, PartialEq)]
pub struct CustomMessage {
    map: Map<String, Value>,
    role: String,
}

/// Why a map is not a valid custom agent message.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CustomMessageError {
    /// The object has no string `role`.
    #[error("custom message role must be a string")]
    MissingRole,
    /// The role belongs to an LLM message and must use that typed variant.
    #[error("role {0} is an LLM role, not a custom role")]
    LlmRole(String),
}

impl CustomMessage {
    /// Validate and wrap a raw message object.
    ///
    /// # Errors
    /// Returns an error when `role` is absent, not a string, or one of the
    /// four LLM roles.
    pub fn new(map: Map<String, Value>) -> Result<Self, CustomMessageError> {
        let role = map
            .get("role")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or(CustomMessageError::MissingRole)?;
        if matches!(
            role.as_str(),
            "system" | "user" | "assistant" | "toolResult"
        ) {
            return Err(CustomMessageError::LlmRole(role));
        }
        Ok(Self { map, role })
    }

    /// The custom role.
    #[must_use]
    pub fn role(&self) -> &str {
        &self.role
    }

    /// The raw object.
    #[must_use]
    pub const fn as_map(&self) -> &Map<String, Value> {
        &self.map
    }

    /// Consume the wrapper and return the raw object.
    #[must_use]
    pub fn into_map(self) -> Map<String, Value> {
        self.map
    }
}

/// One agent transcript message: an LLM message or an application-defined
/// custom role kept as raw JSON.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AgentMessage {
    /// System instructions and tool declarations.
    System(SystemMessage),
    /// A user message.
    User(UserMessage),
    /// An assistant message.
    Assistant(Box<AssistantMessage>),
    /// A tool result.
    ToolResult(ToolResultMessage),
    /// Any other role (app/extension messages), kept as raw JSON so it round-trips.
    Other(CustomMessage),
}

impl AgentMessage {
    /// The wire role.
    #[must_use]
    pub fn role(&self) -> &str {
        match self {
            Self::System(_) => "system",
            Self::User(_) => "user",
            Self::Assistant(_) => "assistant",
            Self::ToolResult(_) => "toolResult",
            Self::Other(message) => message.role(),
        }
    }

    /// Convert to the typed LLM message; custom roles return `None`.
    #[must_use]
    pub fn to_llm(&self) -> Option<Message> {
        match self {
            Self::System(message) => Some(Message::System(message.clone())),
            Self::User(message) => Some(Message::User(message.clone())),
            Self::Assistant(message) => Some(Message::Assistant(message.clone())),
            Self::ToolResult(message) => Some(Message::ToolResult(message.clone())),
            Self::Other(_) => None,
        }
    }
}

impl From<Message> for AgentMessage {
    fn from(message: Message) -> Self {
        match message {
            Message::System(message) => Self::System(message),
            Message::User(message) => Self::User(message),
            Message::Assistant(message) => Self::Assistant(message),
            Message::ToolResult(message) => Self::ToolResult(message),
            other => serde_json::to_value(&other)
                .ok()
                .and_then(|value| serde_json::from_value(value).ok())
                .unwrap_or_else(|| {
                    let mut map = Map::new();
                    map.insert(String::from("role"), Value::String(String::from("unknown")));
                    Self::Other(CustomMessage {
                        map,
                        role: String::from("unknown"),
                    })
                }),
        }
    }
}

impl Serialize for AgentMessage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::System(message) => {
                let value = serde_json::to_value(Message::System(message.clone()))
                    .map_err(serde::ser::Error::custom)?;
                value.serialize(serializer)
            }
            Self::User(message) => {
                let value = serde_json::to_value(Message::User(message.clone()))
                    .map_err(serde::ser::Error::custom)?;
                value.serialize(serializer)
            }
            Self::Assistant(message) => {
                let value = serde_json::to_value(Message::Assistant(message.clone()))
                    .map_err(serde::ser::Error::custom)?;
                value.serialize(serializer)
            }
            Self::ToolResult(message) => {
                let value = serde_json::to_value(Message::ToolResult(message.clone()))
                    .map_err(serde::ser::Error::custom)?;
                value.serialize(serializer)
            }
            Self::Other(message) => message.as_map().serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for AgentMessage {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let role = value
            .get("role")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| serde::de::Error::custom("message role must be a string"))?;
        match role.as_str() {
            "system" | "user" | "assistant" | "toolResult" => {
                let message: Message =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                Ok(Self::from(message))
            }
            custom => {
                let Value::Object(map) = value else {
                    return Err(serde::de::Error::custom("message must be an object"));
                };
                Ok(Self::Other(CustomMessage {
                    map,
                    role: custom.to_owned(),
                }))
            }
        }
    }
}

#[cfg(feature = "specta")]
impl specta::Type for AgentMessage {
    fn definition(types: &mut specta::Types) -> specta::datatype::DataType {
        #[derive(Serialize, specta::Type)]
        #[allow(dead_code, reason = "wire schema definition for specta export")]
        struct CustomAgentMessage {
            role: String,
            #[serde(flatten)]
            extra: Map<String, Value>,
        }
        #[derive(Serialize, specta::Type)]
        #[serde(rename = "AgentMessage", untagged)]
        #[allow(dead_code, reason = "wire schema definition for specta export")]
        enum AgentMessageWire {
            Llm(Box<Message>),
            Custom(CustomAgentMessage),
        }
        AgentMessageWire::definition(types)
    }
}
