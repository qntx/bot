// Ported from earendil-works/pi packages/coding-agent/src/core/tools/bash.ts (MIT).
//! The `bash` shell execution tool.

use std::path::PathBuf;

use ovo_agent::{AgentTool, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Map, Value};

use super::shell_tool::{GUIDELINE, OUTPUT_SCHEMA, ShellExecution, execute_shell};
use crate::context::ToolContext;
use crate::exec::Shell;

const DESCRIPTION: &str = "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.";
const SCHEMA: &str = r#"{"type":"object","required":["command"],"properties":{"command":{"type":"string","description":"Shell command to execute"},"timeout":{"type":"number","description":"Timeout in seconds (optional, no default timeout)"}}}"#;
const SNIPPET: &str = "Execute bash commands (ls, grep, find, etc.)";

/// Bash tool construction options.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BashOptions {
    /// Command prefix prepended to every command.
    pub command_prefix: Option<String>,
    /// Explicit shell path.
    pub shell_path: Option<PathBuf>,
    /// Expose session metadata as `PI_*` environment variables.
    pub expose_session_environment: bool,
}

impl Default for BashOptions {
    fn default() -> Self {
        Self {
            command_prefix: None,
            shell_path: None,
            expose_session_environment: true,
        }
    }
}

/// Built-in bash execution tool.
pub struct BashTool {
    context: ToolContext,
    options: BashOptions,
    declaration: Tool,
    output_schema: Map<String, Value>,
    guidelines: Vec<String>,
}

impl std::fmt::Debug for BashTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("BashTool").finish_non_exhaustive()
    }
}

impl BashTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext, options: BashOptions) -> Self {
        Self {
            context: context.clone(),
            options,
            declaration: super::tool_declaration("bash", DESCRIPTION, SCHEMA),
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

    /// System-prompt guidelines. Empty when session-environment exposure is disabled.
    #[must_use]
    pub fn prompt_guidelines(&self) -> &[String] {
        if self.options.expose_session_environment {
            &self.guidelines
        } else {
            &[]
        }
    }
}

impl AgentTool for BashTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn output_schema(&self) -> Option<&Map<String, Value>> {
        Some(&self.output_schema)
    }

    fn label(&self) -> &'static str {
        "bash"
    }

    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        execute_shell(
            ShellExecution {
                context: self.context.clone(),
                shell: Shell::Bash {
                    path: self.options.shell_path.clone(),
                },
                command_prefix: self.options.command_prefix.clone(),
                expose_session_environment: self.options.expose_session_environment,
                spill_prefix: "pi-bash",
            },
            call,
        )
    }
}
