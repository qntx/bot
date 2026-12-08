//! `core/skills.ts` — skill records, spec validation, and the system-prompt
//! rendering. Discovery and loading land with the filesystem step.

use std::path::PathBuf;
use std::sync::LazyLock;

use ovo_ai::text::{js_len, js_trim};
use regex::Regex;

/// Max name length per the Agent Skills spec.
pub const MAX_NAME_LENGTH: usize = 64;

/// Max description length per the Agent Skills spec.
pub const MAX_DESCRIPTION_LENGTH: usize = 1024;

/// A skill: a `SKILL.md` file's frontmatter reads plus its location.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Skill {
    /// Frontmatter `name`, validated per the spec.
    pub name: String,
    /// Frontmatter `description`; required non-empty.
    pub description: String,
    /// The markdown file the skill loads from.
    pub file_path: PathBuf,
    /// The skill root directory; relative paths resolve against it.
    pub base_dir: PathBuf,
    /// Hidden from the model: invocable only via `/skill:name` commands.
    pub disable_model_invocation: bool,
}

impl Skill {
    /// A skill record, as the loader reads it from a `SKILL.md` file.
    #[must_use]
    pub const fn new(
        name: String,
        description: String,
        file_path: PathBuf,
        base_dir: PathBuf,
        disable_model_invocation: bool,
    ) -> Self {
        Self {
            name,
            description,
            file_path,
            base_dir,
            disable_model_invocation,
        }
    }
}

static NAME_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"^[a-z0-9-]+$").ok());

/// `validateName` per the Agent Skills spec: the validation error messages
/// (empty when valid). Lengths count UTF-16 code units like upstream's
/// `string.length`.
#[must_use]
pub fn validate_name(name: &str) -> Vec<String> {
    let mut errors = Vec::new();
    if js_len(name) > MAX_NAME_LENGTH {
        errors.push(format!(
            "name exceeds {MAX_NAME_LENGTH} characters ({})",
            js_len(name)
        ));
    }
    if !NAME_PATTERN
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(name))
    {
        errors.push(String::from(
            "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)",
        ));
    }
    if name.starts_with('-') || name.ends_with('-') {
        errors.push(String::from("name must not start or end with a hyphen"));
    }
    if name.contains("--") {
        errors.push(String::from("name must not contain consecutive hyphens"));
    }
    errors
}

/// `validateDescription` per the Agent Skills spec.
#[must_use]
pub fn validate_description(description: &str) -> Vec<String> {
    if js_trim(description).is_empty() {
        return vec![String::from("description is required")];
    }
    if js_len(description) > MAX_DESCRIPTION_LENGTH {
        return vec![format!(
            "description exceeds {MAX_DESCRIPTION_LENGTH} characters ({})",
            js_len(description)
        )];
    }
    Vec::new()
}

/// The tool that loads skill files; `Indirect` names none, for a reader
/// reachable only through another tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillReadTool {
    /// The `read` tool.
    Read,
    /// The `bash` tool.
    Bash,
    /// No direct reader; the hint names no tool.
    Indirect,
}

fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// `formatSkillsForPrompt`: the XML rendering per the Agent Skills standard.
///
/// Byte-for-byte including the leading blank lines upstream's caller trims
/// away. Skills with `disable_model_invocation` are excluded; none visible
/// renders as an empty string.
#[must_use]
pub fn format_skills_for_prompt(skills: &[Skill], read_tool: SkillReadTool) -> String {
    let visible: Vec<&Skill> = skills
        .iter()
        .filter(|skill| !skill.disable_model_invocation)
        .collect();
    if visible.is_empty() {
        return String::new();
    }
    let hint = match read_tool {
        SkillReadTool::Read => {
            "Use the read tool to load a skill's file when the task matches its description."
        }
        SkillReadTool::Bash => {
            "Use bash to load a skill's file when the task matches its description."
        }
        SkillReadTool::Indirect => "Load a skill's file when the task matches its description.",
    };
    let mut lines = vec![
        "\n\nThe following skills provide specialized instructions for specific tasks.".to_owned(),
        hint.to_owned(),
        "Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.".to_owned(),
        String::new(),
        "<available_skills>".to_owned(),
    ];
    for skill in visible {
        lines.push("  <skill>".to_owned());
        lines.push(format!("    <name>{}</name>", escape_xml(&skill.name)));
        lines.push(format!(
            "    <description>{}</description>",
            escape_xml(&skill.description)
        ));
        lines.push(format!(
            "    <location>{}</location>",
            escape_xml(&skill.file_path.to_string_lossy())
        ));
        lines.push("  </skill>".to_owned());
    }
    lines.push("</available_skills>".to_owned());
    lines.join("\n")
}
