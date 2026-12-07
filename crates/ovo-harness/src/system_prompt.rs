//! Structured system-prompt construction (`core/system-prompt.ts`).

use std::path::PathBuf;

use ovo_ai::text::get_system_message_text;
use ovo_ai::types::content::TextOrBlocks;
use ovo_ai::types::message::SystemMessage;
use serde_json::{Map, Value};

/// Inputs to system-prompt construction for this slice.
///
/// Custom prompts, append prompts, context files, skills, hidden tools, and
/// custom sections are absent in this slice rather than stubbed.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SystemPromptOptions {
    /// Working directory.
    pub cwd: String,
    /// Tool names whose snippets and rules are listed.
    pub selected_tools: Vec<String>,
    /// Insertion-ordered one-line tool snippets.
    pub tool_snippets: Vec<(String, String)>,
    /// Insertion-ordered guideline bullets keyed by tool name.
    pub tool_guidelines: Vec<(String, Vec<String>)>,
    /// Package directory; documentation paths are direct children of it.
    pub package_dir: PathBuf,
}

impl SystemPromptOptions {
    /// Construct options with pi's default four tools selected.
    #[must_use]
    pub fn new(cwd: impl Into<String>, package_dir: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            selected_tools: crate::tools::DEFAULT_TOOL_NAMES
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
            tool_snippets: Vec::new(),
            tool_guidelines: Vec::new(),
            package_dir: package_dir.into(),
        }
    }
}

fn add_rule(rules: &mut Vec<String>, rule: &str) {
    let normalized = rule.trim();
    if !normalized.is_empty() && !rules.iter().any(|known| known == normalized) {
        rules.push(normalized.to_owned());
    }
}

fn build_rules(selected_tools: &[String], tool_guidelines: &[(String, Vec<String>)]) -> String {
    let mut rules = Vec::new();
    let has_bash = selected_tools.iter().any(|name| name == "bash");
    let has_powershell = selected_tools.iter().any(|name| name == "powershell");
    let has_grep = selected_tools.iter().any(|name| name == "grep");
    let has_find = selected_tools.iter().any(|name| name == "find");
    let has_ls = selected_tools.iter().any(|name| name == "ls");

    if (has_bash || has_powershell) && !has_grep && !has_find && !has_ls {
        if has_bash && has_powershell {
            add_rule(
                &mut rules,
                "Use bash or PowerShell for file operations like listing, searching, and finding files",
            );
        } else if has_powershell {
            add_rule(
                &mut rules,
                "Use PowerShell for file operations like listing, searching, and finding files",
            );
        } else {
            add_rule(&mut rules, "Use bash for file operations like ls, rg, find");
        }
    }

    for name in selected_tools {
        if let Some((_, guidelines)) = tool_guidelines.iter().find(|(tool, _)| tool == name) {
            for rule in guidelines {
                add_rule(&mut rules, rule);
            }
        }
    }
    add_rule(&mut rules, "Be concise in your responses");
    add_rule(
        &mut rules,
        "Show file paths clearly when working with files",
    );
    rules
        .iter()
        .map(|rule| format!("- {rule}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Build the ordered, independently replaceable sections of the structured
/// system prompt. `preamble` is untagged text; every later value includes
/// its XML tag exactly as upstream.
#[must_use]
pub fn build_system_prompt_sections(options: &SystemPromptOptions) -> Vec<(String, String)> {
    let visible_tools: Vec<&str> = options
        .selected_tools
        .iter()
        .filter_map(|name| {
            options
                .tool_snippets
                .iter()
                .find(|(tool, _)| tool == name)
                .map(|_| name.as_str())
        })
        .collect();
    let tools = if visible_tools.is_empty() {
        "(none)".to_owned()
    } else {
        visible_tools
            .iter()
            .map(|name| {
                let snippet = options
                    .tool_snippets
                    .iter()
                    .find(|(tool, _)| tool == name)
                    .map_or("", |(_, snippet)| snippet.as_str());
                format!("- {name}: {snippet}")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let readme = options.package_dir.join("README.md");
    let docs = options.package_dir.join("docs");
    let examples = options.package_dir.join("examples");
    let docs_text = format!(
        "Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):\n- Main documentation: {}\n- Additional docs: {}\n- Examples: {} (extensions, custom tools, SDK)\n- When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory\n- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)\n- Before implementing harness changes, read the relevant docs and examples in full, following related cross-references.",
        readme.display(),
        docs.display(),
        examples.display()
    );
    let mut sections = vec![
        (
            "preamble".to_owned(),
            "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.".to_owned(),
        ),
        (
            "tools".to_owned(),
            format!("<tools>\n{tools}\n\nAdditional tools may be available.\n</tools>"),
        ),
        (
            "rules".to_owned(),
            format!(
                "<rules>\n{}\n</rules>",
                build_rules(&options.selected_tools, &options.tool_guidelines)
            ),
        ),
        ("docs".to_owned(), format!("<docs>\n{docs_text}\n</docs>")),
        (
            "cwd".to_owned(),
            format!("<cwd>\n{}\n</cwd>", options.cwd.replace('\\', "/")),
        ),
    ];
    sections.shrink_to_fit();
    sections
}

fn sections_map(sections: &[(String, String)]) -> Map<String, Value> {
    sections
        .iter()
        .map(|(name, text)| (name.clone(), Value::String(text.clone())))
        .collect()
}

/// Build the complete prompt exactly as the transcript's system message
/// renders it (`getSystemMessageText`).
#[must_use]
pub fn build_system_prompt(options: &SystemPromptOptions) -> String {
    let sections = build_system_prompt_sections(options);
    get_system_message_text(&SystemMessage {
        content: TextOrBlocks::Text(String::new()),
        sections: Some(sections_map(&sections)),
        tools_added: None,
        tools_removed: None,
        timestamp: 0,
    })
}

/// Diff replayed sections against desired sections: changed values in
/// current order, then `null` for removed names. `None` means unchanged.
#[must_use]
pub fn diff_system_prompt_sections(
    previous: &Map<String, Value>,
    current: &[(String, String)],
) -> Option<Map<String, Value>> {
    let mut patch = Map::new();
    for (name, text) in current {
        if previous.get(name).and_then(Value::as_str) != Some(text.as_str()) {
            patch.insert(name.clone(), Value::String(text.clone()));
        }
    }
    for name in previous.keys() {
        if !current.iter().any(|(current_name, _)| current_name == name) {
            patch.insert(name.clone(), Value::Null);
        }
    }
    (!patch.is_empty()).then_some(patch)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        reason = "unit tests use fixed inputs"
    )]
    use super::*;

    fn options(tool_count: usize) -> SystemPromptOptions {
        let mut options = SystemPromptOptions::new("/tmp/work", "/tmp/pkg");
        options.selected_tools = crate::tools::DEFAULT_TOOL_NAMES[..tool_count]
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        options.tool_snippets = crate::tools::DEFAULT_TOOL_NAMES
            .iter()
            .map(|name| ((*name).to_owned(), format!("{name} snippet")))
            .collect();
        options
    }

    #[test]
    fn system_prompt_renders_zero_one_and_four_tools() {
        for count in [0, 1, 4] {
            let prompt = build_system_prompt(&options(count));
            assert!(prompt.contains("<tools>"));
            assert!(prompt.contains("<rules>"));
            assert!(prompt.contains("<cwd>\n/tmp/work\n</cwd>"));
            if count == 0 {
                assert!(prompt.contains("(none)"));
            } else {
                assert!(prompt.contains("- read: read snippet"));
            }
        }
    }

    #[test]
    fn system_prompt_rules_include_shell_and_guideline_variants() {
        let mut options = options(4);
        options.tool_guidelines = vec![(
            "read".to_owned(),
            vec![
                " Read whole files. ".to_owned(),
                "Read whole files.".to_owned(),
            ],
        )];
        let prompt = build_system_prompt(&options);
        assert_eq!(prompt.matches("Read whole files.").count(), 1);
        assert!(prompt.contains("- Be concise in your responses"));
    }

    #[test]
    fn system_prompt_diff_reports_changes_and_removals() {
        let current = vec![
            ("a".to_owned(), "new".to_owned()),
            ("b".to_owned(), "same".to_owned()),
        ];
        let previous = sections_map(&[
            ("a".to_owned(), "old".to_owned()),
            ("b".to_owned(), "same".to_owned()),
            ("gone".to_owned(), "x".to_owned()),
        ]);
        let patch = diff_system_prompt_sections(&previous, &current).expect("patch");
        assert_eq!(patch.get("a"), Some(&Value::String("new".to_owned())));
        assert_eq!(patch.get("gone"), Some(&Value::Null));
        assert!(!patch.contains_key("b"));
        let unchanged = sections_map(&current);
        assert!(diff_system_prompt_sections(&unchanged, &current).is_none());
    }
}
