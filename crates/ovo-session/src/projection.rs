// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
//! The compaction-aware projection of a session branch into model context,
//! working on raw objects so unknown values pass through exactly
//! (`sm.ts` L390–583).

#![expect(
    clippy::excessive_nesting,
    reason = "the projection mirrors upstream branching on raw objects"
)]
#![expect(clippy::collapsible_if, reason = "checks mirror upstream sequencing")]
#![expect(
    clippy::assigning_clones,
    reason = "raw-object copies mirror upstream spreads"
)]

use std::collections::HashMap;

use ovo_agent::AgentMessage;
use ovo_ai::json::{self, JsonError};
use ovo_ai::types::message::ErrorClassification;
use serde_json::{Map, Value};

use crate::entry::Entry;
use crate::js::date_value;

/// Which leaf to project: `undefined` / `null` / id in upstream terms.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum LeafSelector<'a> {
    /// Walk from the last entry (`undefined` upstream).
    Last,
    /// The empty projection (`null` upstream).
    Root,
    /// Walk from this entry; an unknown id falls back to the last entry.
    Id(&'a str),
}

/// The model selected along the path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelSelection {
    /// The provider id.
    pub provider: String,
    /// The model id.
    pub model_id: String,
}

/// One model-visible message, kept as the exact JSON object upstream produces.
#[derive(Clone, Debug)]
pub struct ContextMessage {
    raw: Map<String, Value>,
    error_classification: Option<ErrorClassification>,
}

impl ContextMessage {
    /// Wrap a raw object.
    #[must_use]
    pub const fn from_map(map: Map<String, Value>) -> Self {
        Self {
            raw: map,
            error_classification: None,
        }
    }

    /// The `role` field, when a string.
    #[must_use]
    pub fn role(&self) -> Option<&str> {
        self.raw.get("role").and_then(Value::as_str)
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

    /// Parse into the typed message union. A live assistant retains its
    /// original recovery decision; raw JSON never supplies one.
    ///
    /// # Errors
    /// Returns the `serde_json` error when the object is not a valid message.
    pub fn to_agent_message(&self) -> Result<AgentMessage, JsonError> {
        let mut message = json::from_str(&json::to_string(&self.raw)?)?;
        if let AgentMessage::Assistant(assistant) = &mut message {
            assistant.error_classification = self.error_classification;
        }
        Ok(message)
    }
}

/// The finalized model context.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SessionContext {
    /// The projected messages in order.
    pub messages: Vec<ContextMessage>,
    /// The thinking level in effect at the leaf.
    pub thinking_level: String,
    /// The model in effect at the leaf.
    pub model: Option<ModelSelection>,
}

/// One context entry with its projected messages.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ProjectedEntry<'a> {
    /// The raw append-only entry that owns this contribution.
    pub source: &'a Entry,
    /// Model-visible messages after context edits; empty for state-only
    /// entries and omissions.
    pub messages: Vec<ContextMessage>,
}

/// The provenance-preserving, compaction-aware projection.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SessionProjection<'a> {
    /// One item per context entry.
    pub entries: Vec<ProjectedEntry<'a>>,
    /// All projected messages in order.
    pub messages: Vec<ContextMessage>,
    /// The thinking level in effect at the leaf.
    pub thinking_level: String,
    /// The model in effect at the leaf.
    pub model: Option<ModelSelection>,
}

fn index_of<'a>(entries: &[&'a Entry]) -> HashMap<&'a str, &'a Entry> {
    let mut index = HashMap::with_capacity(entries.len());
    for entry in entries {
        if let Some(id) = entry.id() {
            index.insert(id, *entry);
        }
    }
    index
}

fn walk_indexed<'a>(index: &HashMap<&'a str, &'a Entry>, start: &str) -> Vec<&'a Entry> {
    let mut path: Vec<&Entry> = Vec::new();
    // Entries can repeat by value; the walk compares ids, not pointers.
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut current = index.get(start).copied();
    while let Some(entry) = current {
        if let Some(id) = entry.id() {
            if !seen.insert(id) {
                break;
            }
        }
        path.push(entry);
        current = match entry.parent_id() {
            Some(parent) if !parent.is_empty() => index.get(parent).copied(),
            _ => None,
        };
    }
    path.reverse();
    path
}

/// Walk from `start` to the root and reverse, following non-empty string
/// parents through the last-wins index. The walk stops at the first repeated
/// entry — a deviation from upstream, which loops forever on cycles.
#[must_use]
pub(crate) fn walk_path<'a>(entries: &[&'a Entry], start: Option<&str>) -> Vec<&'a Entry> {
    let Some(start) = start else {
        return Vec::new();
    };
    let index = index_of(entries);
    walk_indexed(&index, start)
}

fn path_for<'a>(entries: &[&'a Entry], leaf: LeafSelector<'_>) -> Vec<&'a Entry> {
    if matches!(leaf, LeafSelector::Root) {
        return Vec::new();
    }
    let index = index_of(entries);
    let start = match leaf {
        LeafSelector::Root => None,
        LeafSelector::Id(id) if index.contains_key(id) => Some(id),
        LeafSelector::Last | LeafSelector::Id(_) => entries.last().and_then(|entry| entry.id()),
    };
    start.map_or_else(Vec::new, |id| walk_indexed(&index, id))
}

fn settings(path: &[&Entry]) -> (String, Option<ModelSelection>) {
    let mut thinking_level = "off".to_owned();
    let mut model = None;
    for entry in path {
        match entry.entry_type() {
            Some("thinking_level_change") => {
                if let Some(level) = entry.as_map().get("thinkingLevel").and_then(Value::as_str) {
                    thinking_level = level.to_owned();
                }
            }
            Some("model_change") => {
                let provider = entry.as_map().get("provider").and_then(Value::as_str);
                let model_id = entry.as_map().get("modelId").and_then(Value::as_str);
                if let (Some(provider), Some(model_id)) = (provider, model_id) {
                    model = Some(ModelSelection {
                        provider: provider.to_owned(),
                        model_id: model_id.to_owned(),
                    });
                }
            }
            Some("message") if entry.as_map().get("preserveModel") != Some(&Value::Bool(true)) => {
                let message = entry.as_map().get("message");
                let role = message.and_then(|m| m.get("role")).and_then(Value::as_str);
                if role == Some("assistant") {
                    let provider = message
                        .and_then(|m| m.get("provider"))
                        .and_then(Value::as_str);
                    let model_id = message.and_then(|m| m.get("model")).and_then(Value::as_str);
                    if let (Some(provider), Some(model_id)) = (provider, model_id) {
                        model = Some(ModelSelection {
                            provider: provider.to_owned(),
                            model_id: model_id.to_owned(),
                        });
                    }
                }
            }
            _ => {}
        }
    }
    (thinking_level, model)
}

/// The latest compaction entry in the list, if any.
#[must_use]
pub fn latest_compaction<'a>(entries: &[&'a Entry]) -> Option<&'a Entry> {
    entries
        .iter()
        .rev()
        .find(|entry| entry.entry_type() == Some("compaction"))
        .copied()
}

fn context_entries_from_path<'a>(path: Vec<&'a Entry>) -> Vec<&'a Entry> {
    let Some(compaction) = latest_compaction(&path) else {
        return path;
    };
    let compaction_id = compaction.id();
    let Some(compaction_position) = path.iter().position(|entry| entry.id() == compaction_id)
    else {
        return path;
    };
    let first_kept = compaction.as_map().get("firstKeptEntryId");
    let mut context: Vec<&Entry> = vec![compaction];
    let mut found_first_kept = false;
    for entry in path.get(..compaction_position).unwrap_or_default() {
        if !found_first_kept {
            if let (Some(id), Some(kept)) = (entry.as_map().get("id"), first_kept) {
                if id == kept {
                    found_first_kept = true;
                }
            }
        }
        if found_first_kept {
            let is_system = entry.entry_type() == Some("message")
                && entry
                    .as_map()
                    .get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(Value::as_str)
                    == Some("system");
            if !is_system {
                context.push(entry);
            }
        }
    }
    for entry in path.get(compaction_position + 1..).unwrap_or_default() {
        context.push(entry);
    }
    context
}

/// The active, compaction-aware session entry list: the path to the leaf,
/// with the entries summarized by the latest compaction replaced by the
/// compaction entry itself (`buildContextEntries`).
#[must_use]
pub fn build_context_entries<'a>(entries: &[&'a Entry], leaf: LeafSelector<'_>) -> Vec<&'a Entry> {
    context_entries_from_path(path_for(entries, leaf))
}

fn timestamp_number(entry: &Entry) -> Value {
    entry
        .as_map()
        .get("timestamp")
        .and_then(date_value)
        .map_or_else(
            // NaN cannot exist in JSON; upstream's NaN serializes as null.
            || Value::Null,
            |ms| Value::Number(ms.into()),
        )
}

/// `sessionEntryToContextMessages`: project one entry into model-visible
/// messages, ignoring context edits.
#[must_use]
pub fn entry_context_messages(entry: &Entry) -> Vec<ContextMessage> {
    match entry.entry_type() {
        Some("message") => {
            let Some(Value::Object(message)) = entry.as_map().get("message") else {
                // Deviation: upstream throws or passes non-objects through.
                return Vec::new();
            };
            let Some(role) = message.get("role").and_then(Value::as_str) else {
                return Vec::new();
            };
            let mut raw = message.clone();
            let content_missing = matches!(raw.get("content"), None | Some(Value::Null));
            if role == "system" && content_missing {
                raw.insert("content".to_owned(), Value::String(String::new()));
            } else if matches!(role, "user" | "assistant" | "toolResult") && content_missing {
                raw.insert("content".to_owned(), Value::Array(Vec::new()));
            }
            vec![ContextMessage {
                raw,
                error_classification: entry.error_classification,
            }]
        }
        Some("custom_message") => {
            let mut map = Map::new();
            map.insert("role".to_owned(), Value::String("custom".to_owned()));
            if let Some(custom_type) = entry.as_map().get("customType") {
                map.insert("customType".to_owned(), custom_type.clone());
            }
            let content = match entry.as_map().get("content") {
                None | Some(Value::Null) => Value::Array(Vec::new()),
                Some(content) => content.clone(),
            };
            map.insert("content".to_owned(), content);
            if let Some(display) = entry.as_map().get("display") {
                map.insert("display".to_owned(), display.clone());
            }
            if let Some(details) = entry.as_map().get("details") {
                map.insert("details".to_owned(), details.clone());
            }
            map.insert("timestamp".to_owned(), timestamp_number(entry));
            vec![ContextMessage::from_map(map)]
        }
        Some("branch_summary") => {
            let summary = entry.as_map().get("summary");
            if !summary.is_some_and(json::is_truthy) {
                return Vec::new();
            }
            let mut map = Map::new();
            map.insert("role".to_owned(), Value::String("branchSummary".to_owned()));
            if let Some(summary) = summary {
                map.insert("summary".to_owned(), summary.clone());
            }
            if let Some(from_id) = entry.as_map().get("fromId") {
                map.insert("fromId".to_owned(), from_id.clone());
            }
            map.insert("timestamp".to_owned(), timestamp_number(entry));
            vec![ContextMessage::from_map(map)]
        }
        Some("compaction") => {
            let mut messages = Vec::new();
            if let Some(system_message) = entry.as_map().get("systemMessage") {
                // Deviation: truthy non-objects are skipped, not spread.
                if json::is_truthy(system_message) {
                    if let Value::Object(system) = system_message {
                        messages.push(ContextMessage::from_map(system.clone()));
                    }
                }
            }
            let mut map = Map::new();
            map.insert(
                "role".to_owned(),
                Value::String("compactionSummary".to_owned()),
            );
            if let Some(summary) = entry.as_map().get("summary") {
                map.insert("summary".to_owned(), summary.clone());
            }
            if let Some(tokens) = entry.as_map().get("tokensBefore") {
                map.insert("tokensBefore".to_owned(), tokens.clone());
            }
            map.insert("timestamp".to_owned(), timestamp_number(entry));
            messages.push(ContextMessage::from_map(map));
            messages
        }
        _ => Vec::new(),
    }
}

/// Project one entry, applying its latest context edit (`projectContextEntry`).
///
/// `replacement` missing treats the edit as absent — a deviation from
/// upstream, which throws.
#[must_use]
pub fn project_context_entry(entry: &Entry, edit: Option<&Entry>) -> Vec<ContextMessage> {
    let messages = entry_context_messages(entry);
    let Some(edit) = edit else {
        return messages;
    };
    let Some(replacement) = edit.as_map().get("replacement") else {
        return messages;
    };
    if replacement.is_null() {
        return Vec::new();
    }
    let content = match replacement {
        Value::Object(wrapper) => wrapper.get("content").cloned(),
        _ => None,
    };
    messages
        .into_iter()
        .map(|mut message| {
            let map = &mut message.raw;
            let role = map
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if !matches!(
                role.as_str(),
                "user" | "assistant" | "toolResult" | "custom"
            ) {
                return message;
            }
            match &content {
                Some(value) => {
                    let replacement_content = if matches!(role.as_str(), "assistant" | "toolResult")
                    {
                        if let Value::String(text) = value {
                            let mut block = Map::new();
                            block.insert("type".to_owned(), Value::String("text".to_owned()));
                            block.insert("text".to_owned(), Value::String(text.clone()));
                            Value::Array(vec![Value::Object(block)])
                        } else {
                            value.clone()
                        }
                    } else {
                        value.clone()
                    };
                    map.insert("content".to_owned(), replacement_content);
                }
                None => {
                    map.shift_remove("content");
                }
            }
            message
        })
        .collect()
}

/// `buildSessionProjection`: the provenance-preserving, compaction-aware
/// projection of the selected branch.
#[must_use]
pub fn build_session_projection<'a>(
    entries: &[&'a Entry],
    leaf: LeafSelector<'_>,
) -> SessionProjection<'a> {
    let path = path_for(entries, leaf);
    let (thinking_level, model) = settings(&path);
    let context_entries = context_entries_from_path(path);
    let mut edits: HashMap<&str, &Entry> = HashMap::new();
    for entry in &context_entries {
        if entry.entry_type() == Some("context_edit") {
            if let Some(target) = entry.as_map().get("targetId").and_then(Value::as_str) {
                edits.insert(target, entry);
            }
        }
    }
    let projected: Vec<ProjectedEntry<'a>> = context_entries
        .iter()
        .enumerate()
        .map(|(index, source)| {
            // Only the newest compaction at index zero contributes a
            // checkpoint and summary.
            let messages = if index > 0 && source.entry_type() == Some("compaction") {
                Vec::new()
            } else {
                let edit = source.id().and_then(|id| edits.get(id).copied());
                project_context_entry(source, edit)
            };
            ProjectedEntry { source, messages }
        })
        .collect();
    let messages = projected
        .iter()
        .flat_map(|entry| entry.messages.iter().cloned())
        .collect();
    SessionProjection {
        entries: projected,
        messages,
        thinking_level,
        model,
    }
}

/// `buildSessionContext`: the finalized model context of the projection.
/// `convertToLlm` is not ported (harness lane): the custom roles pass
/// through unconverted.
#[must_use]
pub fn build_session_context(entries: &[&Entry], leaf: LeafSelector<'_>) -> SessionContext {
    let projection = build_session_projection(entries, leaf);
    SessionContext {
        messages: projection.messages,
        thinking_level: projection.thinking_level,
        model: projection.model,
    }
}
