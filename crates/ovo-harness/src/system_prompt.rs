// Ported from earendil-works/pi packages/coding-agent/src/core/system-prompt.ts (MIT).
//! Structured system-prompt construction (`core/system-prompt.ts`).

use std::path::PathBuf;

use ovo_ai::text::{get_system_message_text, js_trim};
use ovo_ai::types::content::TextOrBlocks;
use ovo_ai::types::message::{Message, SystemMessage};
use ovo_ai::types::model::Model;
use serde_json::{Map, Value};

use crate::resources::context::ContextFile;
use crate::resources::skills::{Skill, SkillReadTool, format_skills_for_prompt};

/// Identity of the model a system prompt is sent to.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SystemPromptModel {
    /// Model id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Provider id.
    pub provider: String,
}

impl From<&Model> for SystemPromptModel {
    fn from(model: &Model) -> Self {
        Self {
            id: model.id.clone(),
            name: model.name.clone(),
            provider: model.provider.to_string(),
        }
    }
}

/// Inputs to system-prompt construction for this slice.
///
/// Hidden tools, forced prompts, and custom sections are absent in this
/// slice rather than stubbed.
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
    /// Replaces the preamble and drops the tools, rules, and docs sections.
    pub custom_prompt: Option<String>,
    /// Appended as the `addendum` section when non-empty.
    pub append_system_prompt: String,
    /// Project context files, rendered as the `project_context` section.
    pub context_files: Vec<ContextFile>,
    /// Skills rendered as the `skills` section when a reader tool is
    /// selected.
    pub skills: Vec<Skill>,
    /// Model the prompt is sent to, rendered as the `model` section.
    pub model: Option<SystemPromptModel>,
    /// Generic extension-contributed sections applied by name before `cwd`.
    pub extra_sections: Vec<(String, String)>,
}

impl SystemPromptOptions {
    /// Construct options with pi's default four tools selected.
    #[must_use]
    pub fn new(cwd: impl Into<String>, package_dir: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            selected_tools: ovo_config::settings::DEFAULT_TOOL_NAMES
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
            tool_snippets: Vec::new(),
            tool_guidelines: Vec::new(),
            package_dir: package_dir.into(),
            custom_prompt: None,
            append_system_prompt: String::new(),
            context_files: Vec::new(),
            skills: Vec::new(),
            model: None,
            extra_sections: Vec::new(),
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
    // Upstream reads the guidelines object by key; one scan of the pairs
    // gives the same first-occurrence lookup per selected tool.
    let guidelines_by_name: std::collections::HashMap<&str, &[String]> = {
        let mut by_name = std::collections::HashMap::new();
        for (name, guidelines) in tool_guidelines {
            by_name
                .entry(name.as_str())
                .or_insert(guidelines.as_slice());
        }
        by_name
    };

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
        if let Some(guidelines) = guidelines_by_name.get(name.as_str()) {
            for rule in *guidelines {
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

/// `renderModel`: names the model by `name`; the parenthetical adds the id
/// only when it differs.
fn render_model(model: &SystemPromptModel) -> String {
    let details = if model.name == model.id {
        format!("provider: {}", model.provider)
    } else {
        format!("id: {}, provider: {}", model.id, model.provider)
    };
    format!(
        "<model>\nYou are powered by the model {} ({details}).\n</model>",
        model.name
    )
}

/// Only the last patch for a section is effective. Bind it on the outgoing
/// copy, leaving historical prompts and unsectioned summary requests alone.
pub(crate) fn bind_request_model(messages: &mut [Message], model: &Model) {
    let current = messages.iter_mut().rev().find_map(|message| match message {
        Message::System(system) => system.sections.as_mut()?.get_mut("model"),
        _ => None,
    });
    if let Some(Value::String(section)) = current {
        *section = render_model(&SystemPromptModel::from(model));
    }
}

/// Build the ordered, independently replaceable sections of the system prompt.
///
/// `preamble` is untagged text; every later value includes its XML tag
/// exactly as upstream. A custom prompt replaces the preamble and drops the
/// tools, rules, and docs sections; the addendum, project context, skills,
/// and cwd sections still append.
#[must_use]
pub fn build_system_prompt_sections(options: &SystemPromptOptions) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    if let Some(custom_prompt) = &options.custom_prompt {
        sections.push(("preamble".to_owned(), custom_prompt.clone()));
    } else {
        sections.push((
            "preamble".to_owned(),
            "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.".to_owned(),
        ));
        // One scan of the snippets: selected tools resolve their snippet
        // through the name map, first occurrence winning like `find` did.
        let snippet_by_name: std::collections::HashMap<&str, &str> = {
            let mut by_name = std::collections::HashMap::new();
            for (name, snippet) in &options.tool_snippets {
                by_name.entry(name.as_str()).or_insert(snippet.as_str());
            }
            by_name
        };
        let visible_tools: Vec<(&str, &str)> = options
            .selected_tools
            .iter()
            .filter_map(|name| {
                snippet_by_name
                    .get(name.as_str())
                    .map(|snippet| (name.as_str(), *snippet))
            })
            .collect();
        let tools = if visible_tools.is_empty() {
            "(none)".to_owned()
        } else {
            visible_tools
                .iter()
                .map(|(name, snippet)| format!("- {name}: {snippet}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        sections.push((
            "tools".to_owned(),
            format!("<tools>\n{tools}\n\nAdditional tools may be available.\n</tools>"),
        ));
        sections.push((
            "rules".to_owned(),
            format!(
                "<rules>\n{}\n</rules>",
                build_rules(&options.selected_tools, &options.tool_guidelines)
            ),
        ));
        let readme = options.package_dir.join("README.md");
        let docs = options.package_dir.join("docs");
        let examples = options.package_dir.join("examples");
        let docs_text = format!(
            "Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):\n- Main documentation: {}\n- Additional docs: {}\n- Examples: {} (extensions, custom tools, SDK)\n- When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory\n- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)\n- Before implementing harness changes, read the relevant docs and examples in full, following related cross-references.",
            readme.display(),
            docs.display(),
            examples.display()
        );
        sections.push(("docs".to_owned(), format!("<docs>\n{docs_text}\n</docs>")));
    }
    if !options.append_system_prompt.is_empty() {
        sections.push((
            "addendum".to_owned(),
            format!("<addendum>\n{}\n</addendum>", options.append_system_prompt),
        ));
    }
    if !options.context_files.is_empty() {
        let files = options
            .context_files
            .iter()
            .map(|file| {
                format!(
                    "<project_instructions path=\"{}\">\n{}\n</project_instructions>",
                    file.path.display(),
                    file.content
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        sections.push((
            "project_context".to_owned(),
            format!(
                "<project_context>\nProject-specific instructions and guidelines:\n\n{files}\n</project_context>"
            ),
        ));
    }
    // `hiddenTools` is absent in this slice, so the declared tools are the
    // selected tools and `Indirect` is unreachable; the selection mirrors
    // upstream's readers list for when hidden tools land.
    let declared = &options.selected_tools;
    let read_tool = if declared.iter().any(|name| name == "read") {
        Some(SkillReadTool::Read)
    } else if declared.iter().any(|name| name == "bash") {
        Some(SkillReadTool::Bash)
    } else {
        None
    };
    if let Some(read_tool) = read_tool.filter(|_| !options.skills.is_empty()) {
        let formatted = format_skills_for_prompt(&options.skills, read_tool);
        let trimmed = js_trim(&formatted);
        if !trimmed.is_empty() {
            sections.push((
                "skills".to_owned(),
                format!("<skills>\n{trimmed}\n</skills>"),
            ));
        }
    }
    if let Some(model) = &options.model {
        sections.push(("model".to_owned(), render_model(model)));
    }
    for (name, body) in &options.extra_sections {
        if let Some(slot) = sections.iter_mut().find(|(existing, _)| existing == name) {
            slot.1.clone_from(body);
        } else {
            sections.push((name.clone(), body.clone()));
        }
    }
    sections.push((
        "cwd".to_owned(),
        format!("<cwd>\n{}\n</cwd>", options.cwd.replace('\\', "/")),
    ));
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
    #![expect(clippy::indexing_slicing, reason = "unit tests use fixed inputs")]
    use super::*;

    fn options(tool_count: usize) -> SystemPromptOptions {
        let mut options = SystemPromptOptions::new("/tmp/work", "/tmp/pkg");
        options.selected_tools = ovo_config::settings::DEFAULT_TOOL_NAMES[..tool_count]
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        options.tool_snippets = ovo_config::settings::DEFAULT_TOOL_NAMES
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
    fn system_prompt_model_section_names_same_and_distinct_ids() {
        let mut same = options(1);
        same.model = Some(SystemPromptModel {
            id: "faux-1".to_owned(),
            name: "faux-1".to_owned(),
            provider: "faux".to_owned(),
        });
        let same_prompt = build_system_prompt(&same);
        assert!(same_prompt.contains(
            "<model>
You are powered by the model faux-1 (provider: faux).
</model>

<cwd>"
        ));
        same.model = Some(SystemPromptModel {
            id: "faux-1".to_owned(),
            name: "Faux One".to_owned(),
            provider: "faux".to_owned(),
        });
        let distinct_prompt = build_system_prompt(&same);
        assert!(distinct_prompt.contains(
            "<model>
You are powered by the model Faux One (id: faux-1, provider: faux).
</model>"
        ));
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
