// Ported from earendil-works/pi packages/coding-agent/src/core/tools/edit.ts (MIT).
//! The `edit` tool.

use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Map, Value, json};

use crate::context::ToolContext;
use crate::edit_diff::{
    Edit, apply_edits_to_normalized_content, apply_replacements_to_original, generate_edit_diff,
    normalize_to_lf,
};
use crate::node_error;
use crate::path::resolve_to_cwd;

const DESCRIPTION: &str = "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.";
const SCHEMA: &str = r#"{"type":"object","required":["path","edits"],"properties":{"path":{"type":"string","description":"Path to the file to edit (relative or absolute)"},"edits":{"type":"array","items":{"type":"object","required":["oldText","newText"],"properties":{"oldText":{"type":"string","description":"Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call."},"newText":{"type":"string","description":"Replacement text for this targeted edit."}}},"description":"One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead."}}}"#;
const SNIPPET: &str = "Make precise file edits with exact text replacement, including multiple disjoint edits in one call";
const GUIDELINES: [&str; 2] = [
    "Use edit for targeted changes. Batch changes to one file in a single call.",
    "Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.",
];

/// Built-in exact-text file edit tool.
pub struct EditTool {
    context: ToolContext,
    declaration: Tool,
    guidelines: Vec<String>,
}

impl std::fmt::Debug for EditTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("EditTool").finish_non_exhaustive()
    }
}

fn is_single_edit(value: &Value) -> bool {
    value.as_object().is_some_and(|object| {
        object.get("oldText").is_some_and(Value::is_string)
            && object.get("newText").is_some_and(Value::is_string)
    })
}

impl EditTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration("edit", DESCRIPTION, SCHEMA),
            guidelines: GUIDELINES.iter().map(|line| (*line).to_owned()).collect(),
        }
    }

    /// System-prompt snippet.
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "the method belongs to the upstream tool object interface although this implementation is constant"
    )]
    pub const fn prompt_snippet(&self) -> &str {
        SNIPPET
    }

    /// System-prompt guidelines.
    #[must_use]
    pub fn prompt_guidelines(&self) -> &[String] {
        &self.guidelines
    }
}

fn split_bom(content: &str) -> (&str, &str) {
    content
        .strip_prefix('\u{feff}')
        .map_or(("", content), |text| ("\u{feff}", text))
}

impl AgentTool for EditTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "edit"
    }

    #[expect(
        clippy::excessive_nesting,
        reason = "upstream argument normalization has nested string/array/object cases that all mutate the same arguments map"
    )]
    fn prepare_arguments(&self, mut arguments: Map<String, Value>) -> Map<String, Value> {
        if let Some(edits) = arguments.get("edits").cloned() {
            if let Some(text) = edits.as_str() {
                if let Ok(parsed) = ovo_ai::json::from_str::<Value>(text) {
                    if parsed.is_array() {
                        arguments.insert(String::from("edits"), parsed);
                    } else if is_single_edit(&parsed) {
                        arguments.insert(String::from("edits"), json!([parsed]));
                    }
                }
            } else if is_single_edit(&edits) {
                arguments.insert(String::from("edits"), json!([edits]));
            }
        }
        let old_text = arguments.get("oldText").and_then(Value::as_str);
        let new_text = arguments.get("newText").and_then(Value::as_str);
        let (Some(old_text), Some(new_text)) = (old_text, new_text) else {
            return arguments;
        };
        let mut edits = arguments
            .get("edits")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        edits.push(json!({"oldText": old_text, "newText": new_text}));
        arguments.shift_remove("oldText");
        arguments.shift_remove("newText");
        arguments.insert(String::from("edits"), Value::Array(edits));
        arguments
    }

    #[expect(
        clippy::excessive_nesting,
        reason = "tool execution keeps upstream's nested validation, cancellation, filesystem, and result branches in one operation"
    )]
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let context = self.context.clone();
        super::single_run(async move {
            let path = call
                .params
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let edits_value = call.params.get("edits").and_then(Value::as_array);
            let Some(edits_value) = edits_value.filter(|edits| !edits.is_empty()) else {
                return Err(String::from(
                    "Edit tool input is invalid. edits must contain at least one replacement.",
                ));
            };
            let edits = edits_value
                .iter()
                .map(|edit| Edit {
                    old_text: edit
                        .get("oldText")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    new_text: edit
                        .get("newText")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                })
                .collect::<Vec<_>>();
            let home = context
                .home_dir
                .as_ref()
                .map(|home_path| home_path.to_string_lossy().into_owned());
            let absolute = resolve_to_cwd(&path, &context.cwd.to_string_lossy(), home.as_deref())
                .map_err(|error| error.to_string())?;
            context
                .mutation_queue
                .run(std::path::Path::new(&absolute), {
                    let absolute = absolute.clone();
                    async move {
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        if let Err(error) = crate::fs_access::access_read_write(&absolute).await {
                            let code = node_error::errno_name(&error);
                            return Err(format!(
                                "Could not edit file: {path}. Error code: {code}."
                            ));
                        }
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        let bytes = match tokio::fs::read(&absolute).await {
                            Ok(bytes) => bytes,
                            Err(error) => {
                                return Err(node_error::fs_error_with_path(
                                    &error, "read", &absolute,
                                ));
                            }
                        };
                        let raw = String::from_utf8_lossy(&bytes).into_owned();
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        let (bom, content) = split_bom(&raw);
                        let normalized = normalize_to_lf(content);
                        let applied =
                            apply_edits_to_normalized_content(&normalized, &edits, &path)?;
                        let edit_diff = generate_edit_diff(
                            &path,
                            &applied.base_content,
                            &applied.new_content,
                            &applied.replacements,
                        );
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        let final_content = format!(
                            "{}{}",
                            bom,
                            if content == normalized {
                                applied.new_content.clone()
                            } else {
                                apply_replacements_to_original(content, &applied.replacements)
                            }
                        );
                        if let Err(error) =
                            tokio::fs::write(&absolute, final_content.as_bytes()).await
                        {
                            return Err(node_error::fs_error_with_path(&error, "open", &absolute));
                        }
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        let mut details = Map::new();
                        details.insert(String::from("diff"), Value::String(edit_diff.diff));
                        details.insert(String::from("patch"), Value::String(edit_diff.patch));
                        if let Some(line) = edit_diff.first_changed_line {
                            details.insert(String::from("firstChangedLine"), json!(line));
                        }
                        let mut result = AgentToolResult::text(format!(
                            "Successfully replaced {} block(s) in {path}.",
                            edits.len()
                        ));
                        result.details = Some(Value::Object(details));
                        Ok(result)
                    }
                })
                .await
                .map_err(|error| error.to_string())?
        })
    }
}
