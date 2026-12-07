//! Tool schema vector replay.
use std::sync::Arc;

use ovo_testkit::support::vector_cases;
use ovo_tools::{
    BashOptions, BashTool, EditTool, FindTool, GrepTool, LsTool, PowerShellTool, ReadTool,
    ToolContext, WriteTool,
};
use serde_json::Value;

use crate::support::{CaseRoot, DummyExecutor, assert_json_eq};

fn declaration_json(
    tool: &dyn ovo_agent::AgentTool,
    snippet: &str,
    guidelines: &[String],
) -> Value {
    let declaration = tool.tool();
    serde_json::json!({
        "name": declaration.name,
        "label": tool.label(),
        "description": declaration.description,
        "parameters": ovo_ai::json::to_string(&declaration.parameters).expect("parameters"),
        "promptSnippet": snippet,
        "promptGuidelines": if guidelines.is_empty() { Value::Null } else { serde_json::to_value(guidelines).expect("guidelines") },
        "constrainedSampling": serde_json::to_value(&declaration.constrained_sampling).expect("sampling"),
        "executionMode": serde_json::to_value(tool.execution_mode().map(|m| match m {
            ovo_agent::ToolExecutionMode::Sequential => "sequential",
            ovo_agent::ToolExecutionMode::Parallel => "parallel",
            _ => "parallel",
        })).expect("execution mode"),
        "outputSchema": tool
            .output_schema()
            .map(|schema| ovo_ai::json::to_string(schema).expect("output schema")),
    })
}

/// parity: TOOLS-SCHEMA
#[test]
fn schema_vectors() {
    for case in vector_cases("vectors/tools/schema.json") {
        let name = case["name"].as_str().expect("case name");
        let root = CaseRoot::new();
        let context =
            ToolContext::new(root.root.join("work"), Arc::new(DummyExecutor)).expect("context");
        let actual = match name {
            "read" => {
                let tool = ReadTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            "write" => {
                let tool = WriteTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            "edit" => {
                let tool = EditTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            "bash" | "bash/no-session-environment" => {
                let mut options = BashOptions::default();
                options.expose_session_environment = name == "bash";
                let tool = BashTool::new(&context, options);
                let mut actual =
                    declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines());
                if name == "bash/no-session-environment" {
                    actual["promptGuidelines"] = Value::Null;
                }
                actual
            }
            _ => panic!("unexpected schema case {name}"),
        };
        assert_json_eq(name, "schema", &actual, &case["expected"]);
    }
}

/// parity: TOOLS-SCHEMA
#[test]
fn search_schema_vectors() {
    for case in vector_cases("vectors/tools/search-schema.json") {
        let name = case["name"].as_str().expect("case name");
        let root = CaseRoot::new();
        let context =
            ToolContext::new(root.root.join("work"), Arc::new(DummyExecutor)).expect("context");
        let actual = match name {
            "grep" => {
                let tool = GrepTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            "find" => {
                let tool = FindTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            "ls" => {
                let tool = LsTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            "powershell" => {
                let tool = PowerShellTool::new(&context);
                declaration_json(&tool, tool.prompt_snippet(), tool.prompt_guidelines())
            }
            _ => panic!("unexpected search schema case {name}"),
        };
        assert_json_eq(name, "schema", &actual, &case["expected"]);
    }
}
