//! `getCurrentSystemMessage` on raw objects: replay every system message
//! into one leading system message holding the current prompt and tools.
//!
//! This is a raw-object port of pi-ai's `utils/transcript.ts`; the typed
//! `ovo_ai::transcript::get_current_system_message` cannot serve here
//! because it drops unknown fields and its section handling reorders keys.

#![expect(
    clippy::excessive_nesting,
    reason = "the replay mirrors upstream nested field handling"
)]
#![expect(clippy::collapsible_if, reason = "checks mirror upstream sequencing")]

use serde_json::{Map, Value};

use crate::projection::{ContextMessage, content_text};

/// Insertion-ordered string-keyed object accumulator with JS semantics:
/// setting an existing key replaces the value in place, deleting shifts.
#[derive(Default)]
struct OrderedObject {
    entries: Vec<(String, Value)>,
}

impl OrderedObject {
    fn set(&mut self, key: &str, value: Value) {
        if let Some(entry) = self.entries.iter_mut().find(|(k, _)| k == key) {
            entry.1 = value;
        } else {
            self.entries.push((key.to_owned(), value));
        }
    }

    fn delete(&mut self, key: &str) {
        if let Some(position) = self.entries.iter().position(|(k, _)| k == key) {
            self.entries.remove(position);
        }
    }

    const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn into_map(self) -> Map<String, Value> {
        self.entries.into_iter().collect()
    }
}

/// Replay every system message in `messages` into one leading system
/// message. `None` when no timestamp was found and no tools exist.
pub(crate) fn current_system_message(messages: &[ContextMessage]) -> Option<Map<String, Value>> {
    let mut contents: Vec<String> = Vec::new();
    let mut sections = OrderedObject::default();
    let mut tools = OrderedObject::default();
    let mut timestamp: Option<Value> = None;

    for message in messages {
        if message.role() != Some("system") {
            continue;
        }
        let map = message.as_map();
        if timestamp.is_none() {
            if let Some(value) = map.get("timestamp") {
                if !value.is_null() {
                    timestamp = Some(value.clone());
                }
            }
        }
        if let Some(content) = map.get("content") {
            let text = content_text(content, "\n");
            if !text.is_empty() {
                contents.push(text);
            }
        }
        if let Some(Value::Object(section_map)) = map.get("sections") {
            for (name, value) in section_map {
                if value.is_null() {
                    sections.delete(name);
                } else {
                    sections.set(name, value.clone());
                }
            }
        }
        if let Some(Value::Array(removed)) = map.get("toolsRemoved") {
            for tool in removed {
                if let Some(name) = tool.get("name").and_then(Value::as_str) {
                    tools.delete(name);
                }
            }
        }
        if let Some(Value::Array(added)) = map.get("toolsAdded") {
            for tool in added {
                if let Some(name) = tool.get("name").and_then(Value::as_str) {
                    tools.set(name, tool.clone());
                }
            }
        }
    }

    if timestamp.is_none() && tools.is_empty() {
        return None;
    }
    let mut result = Map::new();
    result.insert("role".to_owned(), Value::String("system".to_owned()));
    result.insert("content".to_owned(), Value::String(contents.join("\n\n")));
    if !sections.is_empty() {
        result.insert("sections".to_owned(), Value::Object(sections.into_map()));
    }
    if !tools.is_empty() {
        let added: Vec<Value> = tools.into_map().into_values().collect();
        result.insert("toolsAdded".to_owned(), Value::Array(added));
    }
    let timestamp = timestamp.unwrap_or_else(|| Value::Number(0.into()));
    result.insert("timestamp".to_owned(), timestamp);
    Some(result)
}
