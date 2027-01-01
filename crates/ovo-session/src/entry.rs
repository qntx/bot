// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
//! Typed views over session header and entry objects, kept as raw JSON.

use ovo_agent::AgentMessage;
use ovo_ai::json::{self, JsonError};
use ovo_ai::text::js_iso_date_parse;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::{ErrorClassification, SystemMessage};
use ovo_ai::types::usage::Usage;
use serde_json::{Map, Value};

/// A session header line (`type: "session"`), kept as its parsed object.
///
/// The invariant is a string `id`; constructors that cannot guarantee it
/// are crate-internal.
#[derive(Clone, Debug)]
pub struct SessionHeader {
    raw: Map<String, Value>,
}

impl SessionHeader {
    /// Wrap a map already known to satisfy the header predicate.
    pub(crate) const fn from_map_unchecked(map: Map<String, Value>) -> Self {
        Self { raw: map }
    }

    /// The session id; guaranteed to be a string.
    #[must_use]
    pub fn id(&self) -> &str {
        self.raw.get("id").and_then(Value::as_str).unwrap_or("")
    }

    /// The raw `version` value (absent in v1 files).
    #[must_use]
    pub fn version(&self) -> Option<&Value> {
        self.raw.get("version")
    }

    /// The ISO timestamp, when a string.
    #[must_use]
    pub fn timestamp(&self) -> Option<&str> {
        self.raw.get("timestamp").and_then(Value::as_str)
    }

    /// The working directory, when a string.
    #[must_use]
    pub fn cwd(&self) -> Option<&str> {
        self.raw.get("cwd").and_then(Value::as_str)
    }

    /// The parent session path, when a string.
    #[must_use]
    pub fn parent_session(&self) -> Option<&str> {
        self.raw.get("parentSession").and_then(Value::as_str)
    }

    /// The raw object.
    #[must_use]
    pub const fn as_map(&self) -> &Map<String, Value> {
        &self.raw
    }
}

/// One non-header line, kept as its parsed object (unknown types/fields preserved).
#[derive(Clone, Debug)]
pub struct Entry {
    raw: Map<String, Value>,
    // Owned by the live entry, not its JSON. Identical display messages
    // on different branches can have different recovery decisions.
    pub(crate) error_classification: Option<ErrorClassification>,
}

impl Entry {
    /// Wrap a parsed object.
    #[must_use]
    pub const fn from_map(map: Map<String, Value>) -> Self {
        Self {
            raw: map,
            error_classification: None,
        }
    }

    /// The raw object.
    #[must_use]
    pub const fn as_map(&self) -> &Map<String, Value> {
        &self.raw
    }

    /// Consume the wrapper and return the raw object.
    #[must_use]
    pub fn into_map(self) -> Map<String, Value> {
        self.raw
    }

    /// The `type` field, when a string.
    #[must_use]
    pub fn entry_type(&self) -> Option<&str> {
        self.raw.get("type").and_then(Value::as_str)
    }

    /// The `id` field, when a string.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.raw.get("id").and_then(Value::as_str)
    }

    /// The `parentId` field when a string (`null` and non-strings are `None`).
    #[must_use]
    pub fn parent_id(&self) -> Option<&str> {
        self.raw.get("parentId").and_then(Value::as_str)
    }

    /// The `timestamp` field, when a string.
    #[must_use]
    pub fn timestamp(&self) -> Option<&str> {
        self.raw.get("timestamp").and_then(Value::as_str)
    }

    /// The entry timestamp in milliseconds since the Unix epoch.
    #[must_use]
    pub fn timestamp_ms(&self) -> Option<i64> {
        self.timestamp().and_then(js_iso_date_parse)
    }

    /// Typed view; malformed known entries are an error value, never a panic.
    ///
    /// # Errors
    /// Returns [`EntryError`] when the base fields or a required field of a
    /// known entry type is missing or has the wrong shape.
    pub fn kind(&self) -> Result<EntryKind<'_>, EntryError> {
        let entry_type = self.entry_type().ok_or(EntryError::MissingType)?;
        if self.id().is_none() {
            return Err(EntryError::MissingId);
        }
        match entry_type {
            "message" => {
                let mut message = parse_field::<AgentMessage>(&self.raw, entry_type, "message")?;
                if let AgentMessage::Assistant(assistant) = &mut message {
                    assistant.error_classification = self.error_classification;
                }
                Ok(EntryKind::Message(message))
            }
            "thinking_level_change" => Ok(EntryKind::ThinkingLevelChange {
                thinking_level: str_field(&self.raw, entry_type, "thinkingLevel")?,
            }),
            "model_change" => Ok(EntryKind::ModelChange {
                provider: str_field(&self.raw, entry_type, "provider")?,
                model_id: str_field(&self.raw, entry_type, "modelId")?,
            }),
            "usage" => Ok(EntryKind::Usage {
                kind: str_field(&self.raw, entry_type, "kind")?,
                provider: str_field(&self.raw, entry_type, "provider")?,
                model: str_field(&self.raw, entry_type, "model")?,
                usage: parse_field::<Usage>(&self.raw, entry_type, "usage")?,
                note: self.raw.get("note").and_then(Value::as_str),
            }),
            "compaction" => {
                let usage = match self.raw.get("usage") {
                    Some(value) if !value.is_null() => {
                        Some(parse_value::<Usage>(value, entry_type, "usage")?)
                    }
                    _ => None,
                };
                let system_message = match self.raw.get("systemMessage") {
                    Some(value) if !value.is_null() => Some(parse_value::<SystemMessage>(
                        value,
                        entry_type,
                        "systemMessage",
                    )?),
                    _ => None,
                };
                Ok(EntryKind::Compaction {
                    summary: str_field(&self.raw, entry_type, "summary")?,
                    first_kept_entry_id: str_field(&self.raw, entry_type, "firstKeptEntryId")?,
                    tokens_before: number_field(&self.raw, entry_type, "tokensBefore")?,
                    details: self.raw.get("details"),
                    usage,
                    from_hook: self.raw.get("fromHook").and_then(Value::as_bool),
                    system_message,
                })
            }
            "branch_summary" => {
                let usage = match self.raw.get("usage") {
                    Some(value) if !value.is_null() => {
                        Some(parse_value::<Usage>(value, entry_type, "usage")?)
                    }
                    _ => None,
                };
                Ok(EntryKind::BranchSummary {
                    from_id: str_field(&self.raw, entry_type, "fromId")?,
                    summary: str_field(&self.raw, entry_type, "summary")?,
                    details: self.raw.get("details"),
                    usage,
                    from_hook: self.raw.get("fromHook").and_then(Value::as_bool),
                })
            }
            "custom" => Ok(EntryKind::Custom {
                custom_type: str_field(&self.raw, entry_type, "customType")?,
                data: self.raw.get("data"),
            }),
            "custom_message" => Ok(EntryKind::CustomMessage {
                custom_type: str_field(&self.raw, entry_type, "customType")?,
                content: parse_field::<TextOrBlocksWithImages>(&self.raw, entry_type, "content")?,
                display: bool_field(&self.raw, entry_type, "display")?,
                details: self.raw.get("details"),
            }),
            "context_edit" => {
                let replacement =
                    self.raw
                        .get("replacement")
                        .ok_or_else(|| EntryError::MalformedField {
                            entry_type: entry_type.to_owned(),
                            field: "replacement",
                            source: None,
                        })?;
                if !replacement.is_null() && !replacement.is_object() {
                    return Err(EntryError::MalformedField {
                        entry_type: entry_type.to_owned(),
                        field: "replacement",
                        source: None,
                    });
                }
                Ok(EntryKind::ContextEdit {
                    target_id: str_field(&self.raw, entry_type, "targetId")?,
                    replacement: if replacement.is_null() {
                        None
                    } else {
                        Some(replacement)
                    },
                })
            }
            "label" => Ok(EntryKind::Label {
                target_id: str_field(&self.raw, entry_type, "targetId")?,
                label: self.raw.get("label").and_then(Value::as_str),
            }),
            "session_info" => Ok(EntryKind::SessionInfo {
                name: self.raw.get("name").and_then(Value::as_str),
            }),
            other => Ok(EntryKind::Unknown { entry_type: other }),
        }
    }
}

/// A typed view of a known entry kind.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum EntryKind<'a> {
    /// A message entry, parsed into the typed `AgentMessage`.
    Message(AgentMessage),
    /// A thinking level change.
    ThinkingLevelChange {
        /// The new thinking level.
        thinking_level: &'a str,
    },
    /// A model change.
    ModelChange {
        /// The provider id.
        provider: &'a str,
        /// The model id.
        model_id: &'a str,
    },
    /// Model-attributed usage outside LLM context.
    Usage {
        /// Arbitrary usage category, such as `cache_warm`.
        kind: &'a str,
        /// The provider id.
        provider: &'a str,
        /// The model id.
        model: &'a str,
        /// The usage record.
        usage: Usage,
        /// Optional human-readable qualifier.
        note: Option<&'a str>,
    },
    /// A compaction boundary.
    Compaction {
        /// The summary text.
        summary: &'a str,
        /// First entry of the path kept after the compaction.
        first_kept_entry_id: &'a str,
        /// Context tokens before compaction.
        tokens_before: f64,
        /// Extension-specific data.
        details: Option<&'a Value>,
        /// Usage of the summarizing LLM call.
        usage: Option<Usage>,
        /// True when generated by an extension.
        from_hook: Option<bool>,
        /// Prompt and tool state at this boundary.
        system_message: Option<SystemMessage>,
    },
    /// A branch summary.
    BranchSummary {
        /// The abandoned leaf the summary describes.
        from_id: &'a str,
        /// The summary text.
        summary: &'a str,
        /// Extension-specific data.
        details: Option<&'a Value>,
        /// Usage of the summarizing LLM call.
        usage: Option<Usage>,
        /// True when generated by an extension.
        from_hook: Option<bool>,
    },
    /// Extension state entry, invisible to LLM context.
    Custom {
        /// Extension-defined type discriminator.
        custom_type: &'a str,
        /// Extension-specific data.
        data: Option<&'a Value>,
    },
    /// Extension message entry, visible in LLM context.
    CustomMessage {
        /// Extension-defined type discriminator.
        custom_type: &'a str,
        /// The message content.
        content: TextOrBlocksWithImages,
        /// Whether the TUI renders the message.
        display: bool,
        /// Extension-specific data.
        details: Option<&'a Value>,
    },
    /// An append-only context edit.
    ContextEdit {
        /// The edited entry.
        target_id: &'a str,
        /// The replacement object; `None` is JSON null (omit from context).
        replacement: Option<&'a Value>,
    },
    /// A label change.
    Label {
        /// The labelled entry.
        target_id: &'a str,
        /// The label; absent/`null`/empty clears it.
        label: Option<&'a str>,
    },
    /// Session metadata (display name).
    SessionInfo {
        /// The display name.
        name: Option<&'a str>,
    },
    /// Any other entry type.
    Unknown {
        /// The entry type string.
        entry_type: &'a str,
    },
}

/// Why an entry is not a well-formed instance of its type.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EntryError {
    /// The entry has no string `type`.
    #[error("entry type must be a string")]
    MissingType,
    /// The entry has no string `id`.
    #[error("entry id must be a string")]
    MissingId,
    /// A required field is missing or malformed.
    #[error("entry type {entry_type} has a malformed field {field}")]
    MalformedField {
        /// The entry type.
        entry_type: String,
        /// The malformed field.
        field: &'static str,
        /// The JSON error when the field failed typed parsing.
        #[source]
        source: Option<JsonError>,
    },
}

fn parse_value<T: serde::de::DeserializeOwned>(
    value: &Value,
    entry_type: &str,
    field: &'static str,
) -> Result<T, EntryError> {
    let text = json::to_string_exact(value).map_err(|error| EntryError::MalformedField {
        entry_type: entry_type.to_owned(),
        field,
        source: Some(error),
    })?;
    json::from_str(&text).map_err(|error| EntryError::MalformedField {
        entry_type: entry_type.to_owned(),
        field,
        source: Some(error),
    })
}

fn parse_field<T: serde::de::DeserializeOwned>(
    map: &Map<String, Value>,
    entry_type: &str,
    field: &'static str,
) -> Result<T, EntryError> {
    let value = map.get(field).ok_or_else(|| EntryError::MalformedField {
        entry_type: entry_type.to_owned(),
        field,
        source: None,
    })?;
    parse_value(value, entry_type, field)
}

fn str_field<'a>(
    map: &'a Map<String, Value>,
    entry_type: &str,
    field: &'static str,
) -> Result<&'a str, EntryError> {
    map.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| EntryError::MalformedField {
            entry_type: entry_type.to_owned(),
            field,
            source: None,
        })
}

fn bool_field(
    map: &Map<String, Value>,
    entry_type: &str,
    field: &'static str,
) -> Result<bool, EntryError> {
    map.get(field)
        .and_then(Value::as_bool)
        .ok_or_else(|| EntryError::MalformedField {
            entry_type: entry_type.to_owned(),
            field,
            source: None,
        })
}

fn number_field(
    map: &Map<String, Value>,
    entry_type: &str,
    field: &'static str,
) -> Result<f64, EntryError> {
    map.get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| EntryError::MalformedField {
            entry_type: entry_type.to_owned(),
            field,
            source: None,
        })
}
