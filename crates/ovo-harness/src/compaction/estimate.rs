// Ported from earendil-works/pi packages/coding-agent/src/core/compaction/compaction.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/settings-manager.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/compaction.test.ts (MIT).
//! Token accounting and threshold checks for compaction (`compaction.ts`).

use ovo_ai::estimate::{ContextUsageEstimate, calculate_context_tokens};
use ovo_ai::json;
use ovo_ai::text::js_len;
use ovo_ai::transcript::get_current_system_message_raw;
use ovo_ai::types::usage::Usage;
use ovo_session::{ContextMessage, Entry, SessionProjection};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const CHARS_PER_TOKEN: usize = 4;
const ESTIMATED_IMAGE_CHARS: usize = 4800;

const fn ceil_tokens(chars: usize) -> u64 {
    chars.div_ceil(CHARS_PER_TOKEN) as u64
}

fn text_len(value: Option<&Value>) -> usize {
    value.and_then(Value::as_str).map_or(0, js_len)
}

fn text_and_image_content_chars(content: Option<&Value>) -> usize {
    match content {
        Some(Value::String(text)) => js_len(text),
        Some(Value::Array(blocks)) => blocks.iter().fold(0usize, |chars, block| {
            let Some(object) = block.as_object() else {
                return chars;
            };
            match object.get("type").and_then(Value::as_str) {
                Some("text") => chars + text_len(object.get("text")),
                Some("image") => chars + ESTIMATED_IMAGE_CHARS,
                _ => chars,
            }
        }),
        _ => 0,
    }
}

fn stringify_len(value: &Value) -> usize {
    json::to_string(value).map_or(0, |text| js_len(&text))
}

fn system_chars(message: &Map<String, Value>) -> usize {
    let mut chars = text_and_image_content_chars(message.get("content"));
    if let Some(sections) = message.get("sections").and_then(Value::as_object) {
        chars += sections
            .values()
            .map(|section| text_len(Some(section)))
            .sum::<usize>();
    }
    if let Some(tools) = message.get("toolsAdded") {
        chars += stringify_len(tools);
    }
    chars
}

fn assistant_block_chars(block: &Value) -> usize {
    let Some(object) = block.as_object() else {
        return 0;
    };
    match object.get("type").and_then(Value::as_str) {
        Some("text") => text_len(object.get("text")),
        Some("thinking") => text_len(object.get("thinking")),
        Some("toolCall") => {
            text_len(object.get("name")) + object.get("arguments").map_or(0, stringify_len)
        }
        _ => 0,
    }
}

fn assistant_chars(message: &Map<String, Value>) -> usize {
    message
        .get("content")
        .and_then(Value::as_array)
        .map_or(0, |blocks| blocks.iter().map(assistant_block_chars).sum())
}

fn bash_chars(message: &Map<String, Value>) -> usize {
    if message
        .get("excludeFromContext")
        .is_some_and(json::is_truthy)
    {
        return 0;
    }
    text_len(message.get("command")) + text_len(message.get("output"))
}

fn counted_chars(message: &Map<String, Value>) -> usize {
    match message.get("role").and_then(Value::as_str) {
        Some("system") => system_chars(message),
        Some("user" | "custom" | "toolResult") => {
            text_and_image_content_chars(message.get("content"))
        }
        Some("assistant") => assistant_chars(message),
        Some("bashExecution") => bash_chars(message),
        Some("branchSummary" | "compactionSummary") => text_len(message.get("summary")),
        _ => 0,
    }
}

/// `estimateTokens`: the conservative chars/4 estimate of one raw
/// model-visible message object.
///
/// Missing and malformed fields count as zero, mirroring JavaScript's
/// permissive property access at this boundary.
#[must_use]
pub fn estimate_tokens(message: &Map<String, Value>) -> u64 {
    ceil_tokens(counted_chars(message))
}

pub(crate) fn parse_usage_value(value: &Value) -> Option<Usage> {
    let text = json::to_string_pretty_exact(value).ok()?;
    json::from_str(&text).ok()
}

pub(crate) fn usage_from_raw(message: &Map<String, Value>) -> Option<Usage> {
    if message.get("role").and_then(Value::as_str) != Some("assistant") {
        return None;
    }
    if matches!(
        message.get("stopReason").and_then(Value::as_str),
        Some("aborted" | "error")
    ) {
        return None;
    }
    let usage = parse_usage_value(message.get("usage")?)?;
    (calculate_context_tokens(&usage) > 0).then_some(usage)
}

fn assistant_usage(message: &ContextMessage) -> Option<Usage> {
    usage_from_raw(message.as_map())
}

fn last_assistant_usage_info(messages: &[ContextMessage]) -> Option<(Usage, usize)> {
    messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, message)| assistant_usage(message).map(|usage| (usage, index)))
}

/// `getLastAssistantUsage`: the newest valid assistant usage in raw branch
/// entries; aborted, error, and all-zero responses are skipped.
#[must_use]
pub fn last_assistant_usage(entries: &[&Entry]) -> Option<Usage> {
    entries.iter().rev().find_map(|entry| {
        if entry.entry_type() != Some("message") {
            return None;
        }
        entry
            .as_map()
            .get("message")
            .and_then(Value::as_object)
            .and_then(usage_from_raw)
    })
}

/// `estimateContextTokens` over the raw projection messages: use the newest
/// valid assistant usage and estimate only the messages after it.
#[must_use]
pub fn estimate_context_tokens(messages: &[ContextMessage]) -> ContextUsageEstimate {
    let Some((usage, index)) = last_assistant_usage_info(messages) else {
        let tokens = messages
            .iter()
            .map(|message| estimate_tokens(message.as_map()))
            .fold(0u64, u64::saturating_add);
        return ContextUsageEstimate {
            tokens,
            usage_tokens: 0,
            trailing_tokens: tokens,
            last_usage_index: None,
        };
    };
    let usage_tokens = calculate_context_tokens(&usage);
    let trailing_tokens = messages
        .iter()
        .skip(index.saturating_add(1))
        .map(|message| estimate_tokens(message.as_map()))
        .fold(0u64, u64::saturating_add);
    ContextUsageEstimate {
        tokens: usage_tokens.saturating_add(trailing_tokens),
        usage_tokens,
        trailing_tokens,
        last_usage_index: Some(index),
    }
}

/// `estimateProjectedContextTokens`: usage is trusted only when its entry is
/// newer than the latest context edit or compaction boundary.
#[must_use]
pub fn estimate_projected_context_tokens(
    projection: &SessionProjection<'_>,
    branch_entries: &[&Entry],
) -> ContextUsageEstimate {
    let estimate = estimate_context_tokens(&projection.messages);
    if let Some(last_usage_index) = estimate.last_usage_index {
        let mut projected_message_index = 0usize;
        let mut usage_entry_id = None;
        for entry in &projection.entries {
            let next_message_index = projected_message_index.saturating_add(entry.messages.len());
            if last_usage_index < next_message_index {
                usage_entry_id = entry.source.id();
                break;
            }
            projected_message_index = next_message_index;
        }
        let usage_entry_index = usage_entry_id.and_then(|id| {
            branch_entries
                .iter()
                .position(|entry| entry.id() == Some(id))
        });
        let latest_invalidating_entry_index = branch_entries
            .iter()
            .rposition(|entry| matches!(entry.entry_type(), Some("context_edit" | "compaction")));
        if let (Some(usage_index), invalidating) =
            (usage_entry_index, latest_invalidating_entry_index)
            && invalidating.is_none_or(|invalidating| usage_index > invalidating)
        {
            return estimate;
        }
        if usage_entry_index.is_some() && latest_invalidating_entry_index.is_none() {
            return estimate;
        }
    }

    let current_system =
        get_current_system_message_raw(projection.messages.iter().map(ContextMessage::as_map));
    let mut tokens = current_system.as_ref().map_or(0, estimate_tokens);
    for message in &projection.messages {
        if message.role() != Some("system") {
            tokens = tokens.saturating_add(estimate_tokens(message.as_map()));
        }
    }
    ContextUsageEstimate {
        tokens,
        usage_tokens: 0,
        trailing_tokens: tokens,
        last_usage_index: None,
    }
}

const fn default_enabled() -> bool {
    true
}

const fn default_reserve_tokens() -> u64 {
    16_384
}

const fn default_keep_recent_tokens() -> u64 {
    20_000
}

/// Compaction settings (`compaction.ts` `CompactionSettings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct CompactionSettings {
    /// Whether automatic compaction is enabled.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Tokens reserved for the next response.
    #[serde(default = "default_reserve_tokens")]
    pub reserve_tokens: u64,
    /// Approximate recent context to retain unsummarized.
    #[serde(default = "default_keep_recent_tokens")]
    pub keep_recent_tokens: u64,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            reserve_tokens: 16_384,
            keep_recent_tokens: 20_000,
        }
    }
}

/// Per-model compaction override (`settings-manager.ts` model overrides).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompactionModelOverride {
    /// Override for reserved response tokens.
    pub reserve_tokens: Option<u64>,
    /// Override for retained recent tokens.
    pub keep_recent_tokens: Option<u64>,
}

/// Runtime compaction configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompactionOptions {
    /// Ordinary compaction settings.
    pub settings: CompactionSettings,
    /// Overrides keyed as `provider/modelId`.
    pub model_overrides: std::collections::BTreeMap<String, CompactionModelOverride>,
}

impl CompactionOptions {
    /// Settings for one selected model: a `provider/modelId` override first,
    /// then the ordinary values (`settings-manager.ts` L872–L919).
    #[must_use]
    pub fn settings_for(&self, model: Option<&ovo_ai::types::model::Model>) -> CompactionSettings {
        let Some(model) = model else {
            return self.settings;
        };
        let key = format!("{}/{}", model.provider, model.id);
        let Some(override_settings) = self.model_overrides.get(&key) else {
            return self.settings;
        };
        let mut settings = self.settings;
        if let Some(reserve) = override_settings.reserve_tokens {
            settings.reserve_tokens = reserve;
        }
        if let Some(keep) = override_settings.keep_recent_tokens {
            settings.keep_recent_tokens = keep;
        }
        settings
    }
}

/// `shouldCompact`: enabled and above `contextWindow - reserveTokens`.
#[must_use]
pub const fn should_compact(
    context_tokens: u64,
    context_window: u64,
    settings: &CompactionSettings,
) -> bool {
    if !settings.enabled {
        return false;
    }
    if settings.reserve_tokens > context_window {
        return true;
    }
    context_tokens > context_window - settings.reserve_tokens
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::needless_pass_by_value,
        clippy::shadow_unrelated,
        reason = "unit tests build independent fixed-shape cases in sequence"
    )]
    use super::*;

    fn raw(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn estimate_tokens_roles_and_malformed_fields() {
        // Ports compaction.test.ts L226-L286 (token-estimation cases).
        assert_eq!(
            estimate_tokens(&raw(serde_json::json!({"role":"user","content":"abcd"}))),
            1
        );
        assert_eq!(
            estimate_tokens(&raw(serde_json::json!({
                "role":"assistant",
                "content":[
                    {"type":"text","text":"abcd"},
                    {"type":"thinking","thinking":"efgh"},
                    {"type":"toolCall","name":"read","arguments":{"path":"x"}}
                ]
            }))),
            6
        );
        assert_eq!(
            estimate_tokens(&raw(
                serde_json::json!({"role":"toolResult","content":[{"type":"image","data":"x","mimeType":"image/png"}]})
            )),
            1200
        );
        assert_eq!(
            estimate_tokens(&raw(serde_json::json!({"role":"unknown","content":"abcd"}))),
            0
        );
        assert_eq!(estimate_tokens(&raw(serde_json::json!({"role":"user"}))), 0);
    }

    #[test]
    fn calculate_context_tokens_and_zero_values() {
        // Ports compaction.test.ts L193-L202.
        let usage = crate::compaction::testutil::assistant_message("x", 1_000, 500, 200, 100);
        let usage = usage_from_raw(usage.as_map()).unwrap_or_else(|| unreachable!("usage"));
        assert_eq!(calculate_context_tokens(&usage), 1_800);
        let zero = crate::compaction::testutil::assistant_message("x", 0, 0, 0, 0);
        assert!(usage_from_raw(zero.as_map()).is_none());
    }

    #[test]
    fn last_assistant_usage_skips_aborted_errors_zeroes_and_non_assistants() {
        // Ports compaction.test.ts L205-L254.
        use crate::compaction::testutil::{assistant, entry, refs, user};
        let zero = entry(serde_json::json!({
            "type":"message","id":"zero","parentId":null,"timestamp":"t",
            "message":{"role":"assistant","content":[],"api":"a","provider":"p","model":"m","usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},"stopReason":"stop","timestamp":1}
        }));
        let mut aborted_value =
            assistant("abort", Some("zero"), "aborted", 500, 500, 0, 0).into_map();
        aborted_value
            .get_mut("message")
            .and_then(Value::as_object_mut)
            .map(|message| {
                message.insert("stopReason".to_owned(), Value::String("aborted".to_owned()))
            });
        let aborted = Entry::from_map(aborted_value);
        let good = assistant("good", Some("abort"), "good", 100, 50, 0, 0);
        let u = user("u", Some("good"), "hello");
        let entries = [zero, aborted, good, u];
        let usage = last_assistant_usage(&refs(&entries)).unwrap_or_else(|| unreachable!("usage"));
        assert_eq!(calculate_context_tokens(&usage), 150);
        let entries = [user("only-user", None, "hello")];
        assert!(last_assistant_usage(&refs(&entries)).is_none());
    }

    #[test]
    fn estimate_context_tokens_uses_last_usage_anchor_and_estimates_suffix() {
        // Ports compaction.test.ts L256-L271.
        use crate::compaction::testutil::{assistant_message, user_message};
        let messages = [
            user_message("1234"),
            assistant_message("a", 100, 50, 0, 0),
            user_message("12345678"),
        ];
        let estimate = estimate_context_tokens(&messages);
        assert_eq!(estimate.usage_tokens, 150);
        assert_eq!(estimate.trailing_tokens, 2);
        assert_eq!(estimate.tokens, 152);
        assert_eq!(estimate.last_usage_index, Some(1));
    }

    #[test]
    fn estimate_context_tokens_saturates_extreme_usage() {
        use crate::compaction::testutil::{assistant_message, context_message, user_message};
        let half = 1u64 << 63;
        let summed = [
            context_message(serde_json::json!({
                "role":"assistant",
                "content":[{"type":"text","text":"a"}],
                "api":"anthropic-messages","provider":"anthropic","model":"claude-sonnet-4-5",
                "usage":{"input":half,"output":half,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
                "stopReason":"stop","timestamp":1
            })),
            user_message("12345678"),
        ];
        let estimate = estimate_context_tokens(&summed);
        assert_eq!(estimate.usage_tokens, u64::MAX);
        assert_eq!(estimate.trailing_tokens, 2);
        assert_eq!(estimate.tokens, u64::MAX);
        assert_eq!(estimate.last_usage_index, Some(0));

        let direct = [
            assistant_message("a", u64::MAX, 0, 0, 0),
            user_message("12345678"),
        ];
        let estimate = estimate_context_tokens(&direct);
        assert_eq!(estimate.usage_tokens, u64::MAX);
        assert_eq!(estimate.trailing_tokens, 2);
        assert_eq!(estimate.tokens, u64::MAX);
        assert_eq!(estimate.last_usage_index, Some(0));
    }

    #[test]
    fn estimate_context_tokens_ignores_bash_excluded_from_llm_context() {
        // Ports compaction.test.ts L273-L286.
        use crate::compaction::testutil::context_message;
        use crate::compaction::testutil::{assistant_message, user_message};
        let output = "x".repeat(800);
        let make = |excluded| {
            context_message(
                serde_json::json!({"role":"bashExecution","command":"git diff","output":output,"excludeFromContext":excluded,"timestamp":1}),
            )
        };
        let anchor = [
            user_message("Hello"),
            assistant_message("Hi", 100, 50, 0, 0),
        ];
        let mut excluded_messages = anchor.as_slice().to_vec();
        excluded_messages.push(make(true));
        let mut included_messages = anchor.as_slice().to_vec();
        included_messages.push(make(false));
        assert_eq!(
            estimate_context_tokens(&excluded_messages).trailing_tokens,
            0
        );
        assert_eq!(
            estimate_context_tokens(&included_messages).trailing_tokens,
            202
        );
    }

    #[test]
    fn compaction_options_settings_for_merge_rules() {
        // Ports settings-manager.ts L872-L919.
        use ovo_testkit::faux::{FauxOptions, faux_provider};

        let ordinary = CompactionSettings {
            enabled: false,
            reserve_tokens: 1_000,
            keep_recent_tokens: 2_000,
        };
        let faux = faux_provider(FauxOptions::default()).expect("faux");
        let model = faux.get_model().clone();
        let matching_key = format!("{}/{}", model.provider, model.id);
        let mut model_overrides = std::collections::BTreeMap::new();
        model_overrides.insert(
            "other/model".to_owned(),
            CompactionModelOverride {
                reserve_tokens: Some(9_000),
                keep_recent_tokens: Some(8_000),
            },
        );
        let mut options = CompactionOptions {
            settings: ordinary,
            model_overrides,
        };

        assert_eq!(options.settings_for(None), ordinary);
        assert_eq!(options.settings_for(Some(&model)), ordinary);

        options.model_overrides.insert(
            matching_key,
            CompactionModelOverride {
                reserve_tokens: Some(3_000),
                keep_recent_tokens: None,
            },
        );
        let merged = options.settings_for(Some(&model));
        assert_eq!(merged.reserve_tokens, 3_000);
        assert_eq!(merged.keep_recent_tokens, 2_000);
        assert!(!merged.enabled);
    }

    #[test]
    fn should_compact_threshold_and_disabled() {
        // Ports compaction.test.ts L291-L311.
        let settings = CompactionSettings {
            enabled: true,
            reserve_tokens: 10_000,
            keep_recent_tokens: 20_000,
        };
        assert!(should_compact(95_000, 100_000, &settings));
        let disabled = CompactionSettings {
            enabled: false,
            ..settings
        };
        assert!(!should_compact(95_000, 100_000, &disabled));
    }
}
