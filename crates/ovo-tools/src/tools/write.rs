// Ported from earendil-works/pi packages/coding-agent/src/core/tools/write.ts (MIT).
//! The `write` tool.

use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;

use crate::context::ToolContext;
use crate::node_error;
use crate::path::resolve_to_cwd;

const DESCRIPTION: &str = "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.";
const SCHEMA: &str = r#"{"type":"object","required":["path","content"],"properties":{"path":{"type":"string","description":"Path to the file to write (relative or absolute)"},"content":{"type":"string","description":"Content to write to the file"}}}"#;
const SNIPPET: &str = "Create or overwrite files";
const GUIDELINE: &str = "Use write only for new files or complete rewrites.";

/// Built-in file-writing tool.
pub struct WriteTool {
    context: ToolContext,
    declaration: Tool,
    guidelines: Vec<String>,
}

impl std::fmt::Debug for WriteTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("WriteTool").finish_non_exhaustive()
    }
}

impl WriteTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration("write", DESCRIPTION, SCHEMA),
            guidelines: vec![GUIDELINE.to_owned()],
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

impl AgentTool for WriteTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "write"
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
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let content = call
                .params
                .get("content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let home = context
                .home_dir
                .as_ref()
                .map(|home_path| home_path.to_string_lossy().into_owned());
            let absolute = resolve_to_cwd(&path, &context.cwd.to_string_lossy(), home.as_deref())
                .map_err(|error| error.to_string())?;
            let parent = std::path::Path::new(&absolute).parent().map_or_else(
                || String::from("/"),
                |parent_path| parent_path.to_string_lossy().into_owned(),
            );
            context
                .mutation_queue
                .run(std::path::Path::new(&absolute), {
                    let absolute = absolute.clone();
                    async move {
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        if let Err(error) = tokio::fs::create_dir_all(&parent).await {
                            return Err(node_error::fs_error_with_path(&error, "mkdir", &parent));
                        }
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        if let Err(error) = tokio::fs::write(&absolute, content.as_bytes()).await {
                            return Err(node_error::fs_error_with_path(&error, "open", &absolute));
                        }
                        if call.signal.is_cancelled() {
                            return Err(String::from("Operation aborted"));
                        }
                        Ok(format!("Successfully wrote to {path}"))
                    }
                })
                .await
                .map_err(|error| error.to_string())?
                .map(|text| {
                    let mut result = AgentToolResult::text(text);
                    result.details = None;
                    result
                })
        })
    }
}
