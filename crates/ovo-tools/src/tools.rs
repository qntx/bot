// Ported from earendil-works/pi packages/coding-agent/src/core/tools/index.ts (MIT).
//! Built-in coding tool implementations.

mod bash;
mod edit;
mod find;
mod grep;
mod ls;
mod powershell;
mod read;
mod search;
mod shell_tool;
mod write;

use core::future::Future;

pub use bash::{BashOptions, BashTool};
pub use edit::EditTool;
pub use find::FindTool;
use futures::FutureExt as _;
pub use grep::GrepTool;
pub use ls::LsTool;
use ovo_ai::types::tool::{ConstrainedSampling, ConstrainedSamplingConfig, StrictMode, Tool};
pub use powershell::PowerShellTool;
pub use read::ReadTool;
use serde_json::{Map, Value};
pub use write::WriteTool;

/// Construct every built-in coding tool in upstream order: read, bash, powershell, edit, write, grep, find, ls.
#[must_use]
pub fn all_tools(context: &crate::ToolContext) -> Vec<std::sync::Arc<dyn ovo_agent::AgentTool>> {
    vec![
        std::sync::Arc::new(ReadTool::new(context)),
        std::sync::Arc::new(BashTool::new(context, BashOptions::default())),
        std::sync::Arc::new(PowerShellTool::new(context)),
        std::sync::Arc::new(EditTool::new(context)),
        std::sync::Arc::new(WriteTool::new(context)),
        std::sync::Arc::new(GrepTool::new(context)),
        std::sync::Arc::new(FindTool::new(context)),
        std::sync::Arc::new(LsTool::new(context)),
    ]
}

/// Construct the built-in coding tools in upstream order: read, bash, edit, write.
#[must_use]
pub fn coding_tools(context: &crate::ToolContext) -> Vec<std::sync::Arc<dyn ovo_agent::AgentTool>> {
    vec![
        std::sync::Arc::new(ReadTool::new(context)),
        std::sync::Arc::new(BashTool::new(context, BashOptions::default())),
        std::sync::Arc::new(EditTool::new(context)),
        std::sync::Arc::new(WriteTool::new(context)),
    ]
}

fn schema_map(schema: &'static str) -> Map<String, Value> {
    serde_json::from_str(schema).unwrap_or_else(|_| Map::new())
}

fn tool_declaration_plain(name: &str, description: &str, schema: &'static str) -> Tool {
    Tool {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters: schema_map(schema),
        constrained_sampling: None,
    }
}

fn tool_declaration(name: &str, description: &str, schema: &'static str) -> Tool {
    Tool {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters: schema_map(schema),
        constrained_sampling: Some(ConstrainedSampling::Config(
            ConstrainedSamplingConfig::JsonSchema {
                strict: StrictMode::Prefer,
            },
        )),
    }
}

const fn text_block(text: String) -> ovo_ai::types::content::UserContentBlock {
    ovo_ai::types::content::UserContentBlock::Text(ovo_ai::types::content::TextContent {
        text,
        text_signature: None,
    })
}

const fn image_block(data: String, mime_type: String) -> ovo_ai::types::content::UserContentBlock {
    ovo_ai::types::content::UserContentBlock::Image(ovo_ai::types::content::ImageContent {
        data,
        mime_type,
    })
}

fn tool_error(message: String) -> ovo_agent::ToolRunEvent {
    ovo_agent::ToolRunEvent::Finished(Err(ovo_agent::ToolError::new(message)))
}

const fn tool_ok(result: ovo_agent::AgentToolResult) -> ovo_agent::ToolRunEvent {
    ovo_agent::ToolRunEvent::Finished(Ok(result))
}

fn single_run<F>(future: F) -> ovo_agent::ToolRun
where
    F: Future<Output = Result<ovo_agent::AgentToolResult, String>> + Send + 'static,
{
    use futures::StreamExt as _;
    async move {
        match future.await {
            Ok(result) => tool_ok(result),
            Err(message) => tool_error(message),
        }
    }
    .into_stream()
    .boxed()
}
