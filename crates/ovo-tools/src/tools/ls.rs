//! The `ls` directory-listing tool.

use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Value, json};

use super::search;
use crate::context::ToolContext;
use crate::node_error;
use crate::truncate::{DEFAULT_MAX_BYTES, format_size, truncate_head};

const DEFAULT_LIMIT: usize = 500;
const DESCRIPTION: &str = "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to 500 entries or 50KB (whichever is hit first).";
const SCHEMA: &str = r#"{"type":"object","properties":{"path":{"type":"string","description":"Directory to list (default: current directory)"},"limit":{"type":"number","description":"Maximum number of entries to return (default: 500)"}}}"#;
const SNIPPET: &str = "List directory contents";

/// Built-in directory-listing tool.
pub struct LsTool {
    context: ToolContext,
    declaration: Tool,
}

impl std::fmt::Debug for LsTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("LsTool").finish_non_exhaustive()
    }
}

impl LsTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration_plain("ls", DESCRIPTION, SCHEMA),
        }
    }

    /// System-prompt snippet.
    #[must_use]
    #[expect(clippy::unused_self, reason = "constant upstream tool metadata")]
    pub const fn prompt_snippet(&self) -> &str {
        SNIPPET
    }

    /// System-prompt guidelines.
    #[must_use]
    #[expect(clippy::unused_self, reason = "ls has no upstream guidelines")]
    pub const fn prompt_guidelines(&self) -> &[String] {
        &[]
    }
}

fn collator() -> Option<icu_collator::CollatorBorrowed<'static>> {
    let mut options = icu_collator::options::CollatorOptions::default();
    options.strength = Some(icu_collator::options::Strength::Tertiary);
    options.alternate_handling = Some(icu_collator::options::AlternateHandling::NonIgnorable);
    icu_collator::Collator::try_new(icu_collator::CollatorPreferences::default(), options).ok()
}

impl AgentTool for LsTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "ls"
    }

    #[expect(
        clippy::excessive_nesting,
        reason = "ls execution mirrors upstream's validation, collation, per-entry stat, and truncation branches"
    )]
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let context = self.context.clone();
        super::single_run(async move {
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let dir_path = search::resolve_tool_path(
                &context,
                search::value_string(&call.params, "path").as_deref(),
            )?;
            let effective_limit =
                search::effective_limit(search::value_number(&call.params, "limit"), DEFAULT_LIMIT);
            if !tokio::fs::try_exists(&dir_path).await.unwrap_or(false) {
                return Err(format!("Path not found: {dir_path}"));
            }
            let metadata = tokio::fs::metadata(&dir_path)
                .await
                .map_err(|error| node_error::fs_error_with_path(&error, "stat", &dir_path))?;
            if !metadata.is_dir() {
                return Err(format!("Not a directory: {dir_path}"));
            }
            let mut read_dir = tokio::fs::read_dir(&dir_path).await.map_err(|error| {
                format!(
                    "Cannot read directory: {}",
                    node_error::fs_error_with_path(&error, "scandir", &dir_path)
                )
            })?;
            let mut entries = Vec::new();
            while let Some(entry) = read_dir.next_entry().await.map_err(|error| {
                format!(
                    "Cannot read directory: {}",
                    node_error::fs_error_with_path(&error, "scandir", &dir_path)
                )
            })? {
                entries.push(entry.file_name().to_string_lossy().into_owned());
            }
            {
                if let Some(collator) = collator() {
                    entries.sort_by(|a, b| collator.compare(&a.to_lowercase(), &b.to_lowercase()));
                }
            }
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let mut results = Vec::new();
            let mut entry_limit_reached = false;
            for entry in entries {
                if results.len() >= effective_limit {
                    entry_limit_reached = true;
                    break;
                }
                let full = std::path::Path::new(&dir_path).join(&entry);
                let Ok(stat) = tokio::fs::metadata(&full).await else {
                    continue;
                };
                results.push(if stat.is_dir() {
                    format!("{entry}/")
                } else {
                    entry
                });
            }
            if results.is_empty() {
                let mut result = AgentToolResult::text(String::from("(empty directory)"));
                result.details = None;
                return Ok(result);
            }
            let truncation = truncate_head(
                &results.join("\n"),
                crate::TruncationOptions {
                    max_lines: Some(9_007_199_254_740_991),
                    max_bytes: None,
                },
            );
            let mut output = truncation.content.clone();
            let mut notices = Vec::new();
            let mut details = Vec::new();
            if entry_limit_reached {
                notices.push(format!(
                    "{effective_limit} entries limit reached. Use limit={} for more",
                    effective_limit.saturating_mul(2)
                ));
                details.push(("entryLimitReached", json!(effective_limit)));
            }
            if truncation.truncated {
                notices.push(format!(
                    "{} limit reached",
                    format_size(DEFAULT_MAX_BYTES as u64)
                ));
                details.push((
                    "truncation",
                    serde_json::to_value(&truncation).unwrap_or(Value::Null),
                ));
            }
            if !notices.is_empty() {
                output.push_str("\n\n[");
                output.push_str(&notices.join(". "));
                output.push(']');
            }
            let mut result = AgentToolResult::text(output);
            result.details = search::details_with(details);
            Ok(result)
        })
    }
}
