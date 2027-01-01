// Ported from earendil-works/pi packages/ai/src/utils/transcript.ts (MIT).
//! The transcript fold: upstream `utils/transcript.ts`.
//!
//! A `Context`'s `systemPrompt`/`tools` become a leading system message via
//! `normalize_context`; every provider-facing helper then replays the
//! system messages' tool deltas (`toolsAdded`/`toolsRemoved`) and section
//! patches.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::text::{get_system_message_text, system_content_text};
use crate::types::context::Context;
use crate::types::message::{Message, SystemMessage};
use crate::types::tool::{Tool, ToolReference};

/// A transcript with its leading system message folded in: only
/// [`normalize_context`] produces this.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptContext {
    messages: Vec<Message>,
}

impl TranscriptContext {
    /// The folded transcript.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Take the folded transcript.
    #[must_use]
    pub fn into_messages(self) -> Vec<Message> {
        self.messages
    }
}

/// `createInitialSystemMessage`: the leading system message for a prompt
/// and tool set; `None` when both are empty so an empty transcript stays
/// empty.
#[must_use]
pub fn create_initial_system_message(
    system_prompt: Option<&str>,
    tools: Option<&[Tool]>,
) -> Option<SystemMessage> {
    let has_prompt = system_prompt.is_some_and(|p| !p.is_empty());
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    if !has_prompt && !has_tools {
        return None;
    }
    Some(SystemMessage {
        content: crate::types::content::TextOrBlocks::Text(
            system_prompt.unwrap_or_default().to_owned(),
        ),
        sections: None,
        tools_added: has_tools.then(|| tools.unwrap_or_default().to_vec()),
        tools_removed: None,
        timestamp: 0,
    })
}

/// `normalizeContext`: fold `Context.system_prompt`/`tools` into a leading
/// system message. This is the only entry point that produces a
/// [`TranscriptContext`]; every provider-facing function expects the result.
#[must_use]
pub fn normalize_context(context: &Context) -> TranscriptContext {
    let initial =
        create_initial_system_message(context.system_prompt.as_deref(), context.tools.as_deref());
    let mut messages = Vec::with_capacity(context.messages.len() + usize::from(initial.is_some()));
    if let Some(initial) = initial {
        messages.push(Message::System(initial));
    }
    messages.extend(context.messages.iter().cloned());
    TranscriptContext { messages }
}

/// `getInitialSystemMessage`: the leading system message, when the
/// transcript starts with one.
#[must_use]
pub const fn get_initial_system_message(messages: &[Message]) -> Option<&SystemMessage> {
    match messages.first() {
        Some(Message::System(message)) => Some(message),
        _ => None,
    }
}

/// `withoutInitialSystemMessage`: drop the leading system message for APIs
/// that carry the prompt outside the message list.
#[must_use]
pub const fn without_initial_system_message(messages: &[Message]) -> &[Message] {
    let Some((first, rest)) = messages.split_first() else {
        return messages;
    };
    if matches!(first, Message::System(_)) {
        rest
    } else {
        messages
    }
}

/// `getCurrentTools`: the tools available after applying every transcript
/// delta in order.
#[must_use]
pub fn get_current_tools(messages: &[Message]) -> Vec<Tool> {
    current_tools_from_system(messages.iter().filter_map(|message| match message {
        Message::System(message) => Some(message),
        _ => None,
    }))
}

fn current_tools_from_system<'a>(
    messages: impl IntoIterator<Item = &'a SystemMessage>,
) -> Vec<Tool> {
    let mut tools: BTreeMap<&'a str, &'a Tool> = BTreeMap::new();
    // Insertion order is first-declaration order, like upstream's Map.
    let mut order: Vec<&'a str> = Vec::new();
    for message in messages {
        for tool in message.tools_removed.iter().flatten() {
            if tools.remove(tool.name.as_str()).is_some() {
                order.retain(|&name| name != tool.name);
            }
        }
        for tool in message.tools_added.iter().flatten() {
            if tools.insert(tool.name.as_str(), tool).is_none() {
                order.push(tool.name.as_str());
            }
        }
    }
    order
        .into_iter()
        .filter_map(|name| tools.get(name).copied().cloned())
        .collect()
}

/// Patch a section map by one message's `sections` (`null` removes) with
/// upstream's `Map` semantics: a patched name keeps its position, a removed
/// one shifts the later names down.
fn apply_sections(sections: &mut Map<String, Value>, message_sections: &Map<String, Value>) {
    for (name, value) in message_sections {
        if value.is_null() {
            sections.shift_remove(name);
        } else {
            sections.insert(name.clone(), value.clone());
        }
    }
}

/// `getCurrentSystemMessage`: replay every system message into one leading
/// message holding the current prompt and tools.
///
/// Later `content` is appended to the base prompt, `sections` are patched
/// by name, and tools are resolved with [`get_current_tools`].
#[must_use]
pub fn get_current_system_message(messages: &[Message]) -> Option<SystemMessage> {
    let mut content = Vec::new();
    let mut sections: Map<String, Value> = Map::new();
    let mut timestamp = None;
    for message in messages {
        let Message::System(message) = message else {
            continue;
        };
        if timestamp.is_none() {
            timestamp = Some(message.timestamp);
        }
        let text = system_content_text(&message.content);
        if !text.is_empty() {
            content.push(text);
        }
        if let Some(message_sections) = &message.sections {
            apply_sections(&mut sections, message_sections);
        }
    }
    let tools = get_current_tools(messages);
    if timestamp.is_none() && tools.is_empty() {
        return None;
    }
    Some(SystemMessage {
        content: crate::types::content::TextOrBlocks::Text(content.join("\n\n")),
        sections: if sections.is_empty() {
            None
        } else {
            Some(sections)
        },
        tools_added: if tools.is_empty() { None } else { Some(tools) },
        tools_removed: None,
        timestamp: timestamp.unwrap_or(0),
    })
}

/// `getCurrentSystemMessage` on raw message objects, upstream's
/// `TranscriptMessages` (any list of `{ role }` objects, custom roles
/// included), for persisted transcripts such as session files.
///
/// Like upstream, the result is a new object (`role`, `content`,
/// `sections`, `toolsAdded`, `timestamp`) but tool objects, section values
/// and the first non-null `timestamp` are carried over verbatim, so fields
/// the typed [`get_current_system_message`] cannot represent survive.
/// Tools are keyed by their string `name`; `content` contributes its text
/// (a string, or the `text` of its `text` blocks joined by `"\n"`).
#[must_use]
pub fn get_current_system_message_raw<'a>(
    messages: impl IntoIterator<Item = &'a Map<String, Value>>,
) -> Option<Map<String, Value>> {
    let mut content = Vec::new();
    let mut sections = Map::new();
    let mut tools = Map::new();
    let mut timestamp = None;
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("system") {
            continue;
        }
        if timestamp.is_none() {
            timestamp = message
                .get("timestamp")
                .filter(|value| !value.is_null())
                .cloned();
        }
        let text = message.get("content").map_or_default(raw_content_text);
        if !text.is_empty() {
            content.push(text);
        }
        if let Some(Value::Object(message_sections)) = message.get("sections") {
            apply_sections(&mut sections, message_sections);
        }
        for tool in raw_tools(message, "toolsRemoved") {
            if let Some(name) = tool.get("name").and_then(Value::as_str) {
                tools.shift_remove(name);
            }
        }
        for tool in raw_tools(message, "toolsAdded") {
            if let Some(name) = tool.get("name").and_then(Value::as_str) {
                tools.insert(name.to_owned(), tool.clone());
            }
        }
    }
    if timestamp.is_none() && tools.is_empty() {
        return None;
    }
    let mut result = Map::new();
    result.insert("role".to_owned(), Value::from("system"));
    result.insert("content".to_owned(), Value::from(content.join("\n\n")));
    if !sections.is_empty() {
        result.insert("sections".to_owned(), Value::Object(sections));
    }
    if !tools.is_empty() {
        result.insert("toolsAdded".to_owned(), tools.into_values().collect());
    }
    result.insert(
        "timestamp".to_owned(),
        timestamp.unwrap_or_else(|| Value::from(0)),
    );
    Some(result)
}

/// The array under `key` of a raw system message, empty when absent.
fn raw_tools<'a>(message: &'a Map<String, Value>, key: &str) -> &'a [Value] {
    message
        .get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// `contentText` of a raw `content` value.
fn raw_content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .map(|block| {
                block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// `getCurrentSystemPrompt`: the current system prompt text after
/// replaying every system message.
#[must_use]
pub fn get_current_system_prompt(messages: &[Message]) -> String {
    get_current_system_message(messages).map_or_default(|message| get_system_message_text(&message))
}

/// `collapseSystemMessages`: the replayed system message leads, and every
/// later system message is dropped — for APIs without mid-conversation
/// system messages.
#[must_use]
pub fn collapse_system_messages(context: &TranscriptContext) -> TranscriptContext {
    let head = get_current_system_message(context.messages());
    let mut messages = Vec::with_capacity(context.messages().len() + usize::from(head.is_some()));
    if let Some(head) = head {
        messages.push(Message::System(head));
    }
    messages.extend(
        context
            .messages()
            .iter()
            .filter(|message| !matches!(message, Message::System(_)))
            .cloned(),
    );
    TranscriptContext { messages }
}

/// `resolveTranscript`: keep later system messages in place when the model
/// accepts them; otherwise collapse them.
#[must_use]
pub fn resolve_transcript(
    context: &TranscriptContext,
    supports_mid_convo_system_messages: Option<bool>,
) -> TranscriptContext {
    if supports_mid_convo_system_messages.unwrap_or(false) {
        TranscriptContext {
            messages: context.messages.clone(),
        }
    } else {
        collapse_system_messages(context)
    }
}

/// `toToolDeclaration`: strip executable and display-only fields before
/// transcript comparison or persistence (upstream round-trips through JSON;
/// our `Tool` is already the declaration shape).
#[must_use]
pub fn to_tool_declaration(tool: &Tool) -> Tool {
    tool.clone()
}

/// `declarationsEqual`: whether two tools declare the same interface to the
/// model.
///
/// Compares the fields directly and `parameters` through `ovo_ai::json` to
/// preserve exact JS key-order and number semantics without cloning either tool.
#[must_use]
pub fn declarations_equal(left: &Tool, right: &Tool) -> bool {
    left.name == right.name
        && left.description == right.description
        && left.constrained_sampling == right.constrained_sampling
        && matches!(
            (
                crate::json::to_vec(&left.parameters),
                crate::json::to_vec(&right.parameters),
            ),
            (Ok(left_bytes), Ok(right_bytes)) if left_bytes == right_bytes
        )
}

/// `getToolStateChanges`: the difference of two complete tool states. A
/// changed definition is a removal followed by an addition.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolStateChanges {
    /// Declarations newly available (or redeclared with different content).
    pub tools_added: Vec<Tool>,
    /// Tools no longer available.
    pub tools_removed: Vec<ToolReference>,
}

/// `getToolStateChanges` on two complete tool states.
#[must_use]
pub fn get_tool_state_changes(previous: &[Tool], current: &[Tool]) -> ToolStateChanges {
    let previous_tools: BTreeMap<&str, &Tool> = previous
        .iter()
        .map(|tool| (tool.name.as_str(), tool))
        .collect();
    let current_tools: BTreeMap<&str, &Tool> = current
        .iter()
        .map(|tool| (tool.name.as_str(), tool))
        .collect();
    ToolStateChanges {
        tools_added: current
            .iter()
            .filter(|tool| {
                previous_tools
                    .get(tool.name.as_str())
                    .is_none_or(|prior| !declarations_equal(prior, tool))
            })
            .map(to_tool_declaration)
            .collect(),
        tools_removed: previous
            .iter()
            .filter(|tool| {
                current_tools
                    .get(tool.name.as_str())
                    .is_none_or(|current_tool| !declarations_equal(tool, current_tool))
            })
            .map(|tool| ToolReference {
                name: tool.name.clone(),
            })
            .collect(),
    }
}

/// `getDeclaredTools`: every definition referenced by transcript tool
/// state, in first-declaration order.
#[must_use]
pub fn get_declared_tools(messages: &[Message]) -> Vec<Tool> {
    let mut order: Vec<&str> = Vec::new();
    let mut declared: BTreeMap<&str, &Tool> = BTreeMap::new();
    for message in messages {
        let Message::System(message) = message else {
            continue;
        };
        for tool in message.tools_added.iter().flatten() {
            if declared.insert(tool.name.as_str(), tool).is_none() {
                order.push(tool.name.as_str());
            }
        }
    }
    order
        .into_iter()
        .filter_map(|name| declared.get(name).copied().cloned())
        .collect()
}

/// `hasNonAdditiveToolChanges`: whether tool history contains a removal or
/// same-name redeclaration that an addition-only transport cannot replay.
#[must_use]
pub fn has_non_additive_tool_changes(messages: &[Message]) -> bool {
    last_non_additive_tool_change(messages.iter().filter_map(|message| match message {
        Message::System(message) => Some(message),
        _ => None,
    })) >= 0
}

/// Index of the last system message with a removal or same-name
/// redeclaration, or -1. A name declared before counts as a redeclaration
/// even after its removal (Kimi K3 ignores a removed tool that a later tool
/// message declares again).
fn last_non_additive_tool_change<'a>(
    system_messages: impl IntoIterator<Item = &'a SystemMessage>,
) -> isize {
    let mut declared = std::collections::BTreeSet::new();
    let mut last = -1isize;
    for (index, message) in system_messages.into_iter().enumerate() {
        if message
            .tools_removed
            .as_ref()
            .is_some_and(|r| !r.is_empty())
        {
            last = isize::try_from(index).unwrap_or(isize::MAX);
        }
        for tool in message.tools_added.iter().flatten() {
            if !declared.insert(tool.name.as_str()) {
                last = isize::try_from(index).unwrap_or(isize::MAX);
            }
        }
    }
    last
}

/// `TranscriptToolSupport`: how a transport can express tool changes after
/// the first request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscriptToolSupport {
    /// Only the top-level tool list exists; it always holds current tools.
    None,
    /// Tools can be added at a later message, not removed or redefined.
    Additions,
    /// Every tool is declared in place; a later declaration replaces an
    /// earlier one. Removals are announced as text.
    Changes,
}

/// `TranscriptTools`: split tool declarations between the top-level request
/// field and in-place changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptTools {
    /// Tools sent in the top-level request field.
    pub request_tools: Vec<Tool>,
    /// Number of leading system messages whose tool changes `request_tools`
    /// already holds; every later system message carries its own changes.
    pub folded_system_messages: usize,
}

/// `resolveTranscriptTools`: split tool declarations between the top-level
/// request field and in-place changes.
#[must_use]
pub fn resolve_transcript_tools(
    messages: &[Message],
    support: TranscriptToolSupport,
) -> TranscriptTools {
    let system_iter = || {
        messages.iter().filter_map(|message| match message {
            Message::System(message) => Some(message),
            _ => None,
        })
    };
    match support {
        TranscriptToolSupport::None => {
            let mut folded_system_messages = 0usize;
            let request_tools = current_tools_from_system(system_iter().inspect(|_| {
                folded_system_messages += 1;
            }));
            TranscriptTools {
                request_tools,
                folded_system_messages,
            }
        }
        TranscriptToolSupport::Changes => TranscriptTools {
            request_tools: Vec::new(),
            folded_system_messages: 0,
        },
        TranscriptToolSupport::Additions => {
            let system_messages: Vec<&SystemMessage> = system_iter().collect();
            let initial_fold = usize::from(get_initial_system_message(messages).is_some());
            let last = last_non_additive_tool_change(system_messages.iter().copied());
            let folded = initial_fold.max(usize::try_from(last + 1).unwrap_or(0));
            TranscriptTools {
                request_tools: current_tools_from_system(system_messages.into_iter().take(folded)),
                folded_system_messages: folded,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::tool::{ConstrainedSampling, ConstrainedSamplingConfig, StrictMode};

    fn tool(name: &str, description: &str, parameters: Map<String, Value>) -> Tool {
        Tool {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters,
            constrained_sampling: None,
        }
    }

    #[test]
    fn declarations_equal_checks_fields_and_js_parameters() {
        let mut params_a = Map::new();
        params_a.insert(String::from("b"), Value::from(1));
        params_a.insert(String::from("1"), Value::from(1.0));

        let mut params_b = Map::new();
        params_b.insert(String::from("1"), Value::from(1));
        params_b.insert(String::from("b"), Value::from(1.0));

        assert!(
            declarations_equal(&tool("t", "d", params_a.clone()), &tool("t", "d", params_b)),
            "array-index key ordering and JS numeric equality must match"
        );

        let mut params_order = Map::new();
        params_order.insert(String::from("a"), Value::from(1));
        params_order.insert(String::from("b"), Value::from(2));
        let mut params_order_swapped = Map::new();
        params_order_swapped.insert(String::from("b"), Value::from(2));
        params_order_swapped.insert(String::from("a"), Value::from(1));
        assert!(
            !declarations_equal(
                &tool("t", "d", params_order),
                &tool("t", "d", params_order_swapped),
            ),
            "non-index parameter key order must matter"
        );

        assert!(
            !declarations_equal(
                &tool("t", "d", params_a.clone()),
                &tool("t2", "d", params_a.clone())
            ),
            "name mismatch"
        );
        assert!(
            !declarations_equal(
                &tool("t", "d", params_a.clone()),
                &tool("t", "d2", params_a.clone())
            ),
            "description mismatch"
        );
        let mut constrained = tool("t", "d", params_a.clone());
        constrained.constrained_sampling = Some(ConstrainedSampling::Config(
            ConstrainedSamplingConfig::JsonSchema {
                strict: StrictMode::Require,
            },
        ));
        assert!(
            !declarations_equal(&tool("t", "d", params_a), &constrained),
            "constrained_sampling mismatch"
        );
    }
}
