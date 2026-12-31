// Ported from earendil-works/pi packages/coding-agent/src/core/tools/powershell.ts (MIT).
//! The `powershell` shell execution tool.

use ovo_agent::{AgentTool, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Map, Value};

use super::shell_tool::{GUIDELINE, OUTPUT_SCHEMA, ShellExecution, execute_shell};
use crate::context::ToolContext;
use crate::exec::Shell;

const DESCRIPTION: &str = "Execute a PowerShell command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.";
const SCHEMA: &str = r#"{"type":"object","required":["command"],"properties":{"command":{"type":"string","description":"Shell command to execute"},"timeout":{"type":"number","description":"Timeout in seconds (optional, no default timeout)"}}}"#;
const SNIPPET: &str = "Execute PowerShell commands";

/// Built-in PowerShell execution tool.
pub struct PowerShellTool {
    context: ToolContext,
    declaration: Tool,
    // Upstream's `createShellToolDefinition` declares `bashOutputSchema` for
    // both `bash` and `powershell`, so the bytes are shared rather than copied.
    output_schema: Map<String, Value>,
    guidelines: Vec<String>,
}

impl std::fmt::Debug for PowerShellTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PowerShellTool")
            .finish_non_exhaustive()
    }
}

impl PowerShellTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration("powershell", DESCRIPTION, SCHEMA),
            output_schema: super::schema_map(OUTPUT_SCHEMA),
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

impl AgentTool for PowerShellTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn output_schema(&self) -> Option<&Map<String, Value>> {
        Some(&self.output_schema)
    }

    fn label(&self) -> &'static str {
        "powershell"
    }

    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        execute_shell(
            ShellExecution {
                context: self.context.clone(),
                shell: Shell::PowerShell,
                command_prefix: None,
                expose_session_environment: true,
                spill_prefix: "pi-powershell",
            },
            call,
        )
    }
}
