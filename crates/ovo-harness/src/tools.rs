//! Built-in tool registry, selection, modifiers, and transcript restore.

use std::sync::Arc;

use ovo_agent::AgentTool;
use ovo_ai::transcript::get_current_tools;
use ovo_ai::types::message::Message;
use ovo_tools::{
    BashOptions, BashTool, EditTool, FindTool, GrepTool, LsTool, PowerShellTool, ReadTool,
    ToolContext, WriteTool,
};
use serde_json::Value;

/// Pi's default coding-tool names.
pub const DEFAULT_TOOL_NAMES: [&str; 4] = ["read", "bash", "edit", "write"];

/// Tool selection option (`--tools` / `--no-tools`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolsOption {
    /// Use the default list; a resumed transcript may restore its recorded loadout.
    #[default]
    Default,
    /// Plain names/patterns replace the default list.
    Allow(Vec<String>),
    /// Only `+name`/`-name` modifiers change the default list.
    Modify(Vec<String>),
    /// No tools (`--no-tools`).
    None,
}

/// Invalid tool-list syntax.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ToolListError {
    /// Plain entries and modifiers were mixed.
    #[error("tool names cannot be mixed with +name or -name entries")]
    Mixed,
    /// A modifier used a wildcard.
    #[error("+name and -name entries take exact tool names, not patterns: {0}")]
    PatternModifier(String),
}

/// Tool selection failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ToolsError {
    /// The list syntax is invalid.
    #[error("{0}")]
    List(#[from] ToolListError),
}

/// Whether an entry is a `+name` or `-name` modifier.
#[must_use]
pub fn is_tool_modifier(entry: &str) -> bool {
    entry.starts_with('+') || entry.starts_with('-')
}

/// Validate a tool list (`getToolListError`).
///
/// # Errors
/// Returns upstream's mixed-list or modifier-pattern error.
pub fn validate_tool_list(entries: &[String]) -> Result<(), ToolListError> {
    let modifiers = entries
        .iter()
        .filter(|entry| is_tool_modifier(entry))
        .count();
    if modifiers == 0 {
        return Ok(());
    }
    if modifiers < entries.len() {
        return Err(ToolListError::Mixed);
    }
    if let Some(pattern) = entries.iter().find(|entry| entry.contains('*')) {
        return Err(ToolListError::PatternModifier(pattern.clone()));
    }
    Ok(())
}

/// Build a typed tools option from CLI-style entries. `None` means
/// `--no-tools`; `None` entries mean the default.
///
/// # Errors
/// Returns [`ToolListError`] for invalid modifier use.
pub fn parse_tools_option(
    entries: Option<Vec<String>>,
    no_tools: bool,
) -> Result<ToolsOption, ToolListError> {
    if no_tools {
        return Ok(ToolsOption::None);
    }
    let Some(entries) = entries else {
        return Ok(ToolsOption::Default);
    };
    validate_tool_list(&entries)?;
    if entries.iter().any(|entry| is_tool_modifier(entry)) {
        Ok(ToolsOption::Modify(entries))
    } else {
        Ok(ToolsOption::Allow(entries))
    }
}

/// Apply `+name`/`-name` entries to `base` in order (`applyToolModifiers`).
#[must_use]
pub fn apply_tool_modifiers(base: &[String], entries: &[String]) -> Vec<String> {
    let mut tools = base.to_vec();
    for entry in entries {
        if !is_tool_modifier(entry) {
            continue;
        }
        let name = &entry[1..];
        let index = tools.iter().position(|tool| tool == name);
        if entry.starts_with('+') && index.is_none() && !name.is_empty() {
            tools.push(name.to_owned());
        } else if entry.starts_with('-')
            && let Some(index) = index
        {
            tools.remove(index);
        }
    }
    tools
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    let pattern = pattern.as_bytes();
    let name = name.as_bytes();
    let (mut p, mut n) = (0usize, 0usize);
    let mut star = None;
    while n < name.len() {
        if p < pattern.len() && pattern.get(p) == name.get(n) {
            p += 1;
            n += 1;
        } else if p < pattern.len() && pattern.get(p) == Some(&b'*') {
            star = Some((p, n));
            p += 1;
        } else if let Some((star_p, star_n)) = star {
            p = star_p + 1;
            n = star_n + 1;
            star = Some((star_p, star_n + 1));
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern.get(p) == Some(&b'*') {
        p += 1;
    }
    p == pattern.len()
}

/// Create an exact-or-`*`-wildcard tool-name matcher (`createToolNameMatcher`).
pub fn create_tool_name_matcher(entries: &[String]) -> impl Fn(&str) -> bool + Send + Sync {
    let entries = entries.to_vec();
    move |name| {
        entries.iter().any(|entry| {
            if entry.contains('*') {
                wildcard_match(entry, name)
            } else {
                entry == name
            }
        })
    }
}

/// Initial selected names for a tools option over the `defaultTools` base
/// (sdk.ts L283: the setting replaces `DEFAULT_TOOL_NAMES`, and modifiers
/// apply to it). Patterns are preserved here; the loadout resolves them
/// against registered tools.
///
/// # Errors
/// Returns [`ToolsError`] for invalid lists.
pub fn selected_tool_names(
    option: &ToolsOption,
    settings_default: Option<&[String]>,
) -> Result<Vec<String>, ToolsError> {
    let base: Vec<String> = settings_default.map_or_else(
        || DEFAULT_TOOL_NAMES.map(str::to_owned).to_vec(),
        <[String]>::to_vec,
    );
    match option {
        ToolsOption::Default => Ok(base),
        ToolsOption::None => Ok(Vec::new()),
        ToolsOption::Allow(entries) => {
            validate_tool_list(entries)?;
            Ok(entries.clone())
        }
        ToolsOption::Modify(entries) => {
            validate_tool_list(entries)?;
            Ok(apply_tool_modifiers(&base, entries))
        }
    }
}

/// Whether the option derives from the default list and therefore restores
/// a transcript loadout.
#[must_use]
pub const fn uses_default_tools(option: &ToolsOption) -> bool {
    matches!(option, ToolsOption::Default | ToolsOption::Modify(_))
}

/// Modifier entries of a default-list selection, empty for plain defaults.
#[must_use]
pub fn default_tool_modifiers(option: &ToolsOption) -> Vec<String> {
    match option {
        ToolsOption::Modify(entries) => entries.clone(),
        _ => Vec::new(),
    }
}

/// Registry of the eight built-in tools in upstream order
/// (`createAllToolDefinitions`: read, bash, powershell, edit, write, grep,
/// find, ls).
pub struct ToolRegistry {
    tools: Vec<Arc<dyn AgentTool>>,
    snippets: Vec<(String, String)>,
    guidelines: Vec<(String, Vec<String>)>,
}

impl std::fmt::Debug for ToolRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolRegistry")
            .field(
                "tools",
                &self
                    .tools
                    .iter()
                    .map(|tool| tool.tool().name.clone())
                    .collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

fn normalize_snippet(text: &str) -> Option<String> {
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!one_line.is_empty()).then_some(one_line)
}

fn normalize_guidelines(guidelines: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for guideline in guidelines {
        let normalized = guideline.trim();
        if !normalized.is_empty() && !out.iter().any(|known| known == normalized) {
            out.push(normalized.to_owned());
        }
    }
    out
}

impl ToolRegistry {
    /// Construct the registry for a tool context. The bash options carry
    /// the `shellCommandPrefix`/`shellPath` settings values (agent-session.ts
    /// L3835-L3836 — ovo-tools itself never learns about settings).
    #[must_use]
    pub fn new(context: &ToolContext, bash_options: BashOptions) -> Self {
        let read = ReadTool::new(context);
        let bash = BashTool::new(context, bash_options);
        let powershell = PowerShellTool::new(context);
        let edit = EditTool::new(context);
        let write = WriteTool::new(context);
        let grep = GrepTool::new(context);
        let find = FindTool::new(context);
        let ls = LsTool::new(context);
        let concrete: Vec<(&str, &str, Vec<String>)> = vec![
            (
                "read",
                read.prompt_snippet(),
                read.prompt_guidelines().to_vec(),
            ),
            (
                "bash",
                bash.prompt_snippet(),
                bash.prompt_guidelines().to_vec(),
            ),
            (
                "powershell",
                powershell.prompt_snippet(),
                powershell.prompt_guidelines().to_vec(),
            ),
            (
                "edit",
                edit.prompt_snippet(),
                edit.prompt_guidelines().to_vec(),
            ),
            (
                "write",
                write.prompt_snippet(),
                write.prompt_guidelines().to_vec(),
            ),
            (
                "grep",
                grep.prompt_snippet(),
                grep.prompt_guidelines().to_vec(),
            ),
            (
                "find",
                find.prompt_snippet(),
                find.prompt_guidelines().to_vec(),
            ),
            ("ls", ls.prompt_snippet(), ls.prompt_guidelines().to_vec()),
        ];
        let snippets = concrete
            .iter()
            .filter_map(|(name, snippet, _)| {
                normalize_snippet(snippet).map(|snippet| ((*name).to_owned(), snippet))
            })
            .collect();
        let guidelines = concrete
            .iter()
            .filter_map(|(name, _, guidelines)| {
                let normalized = normalize_guidelines(guidelines);
                (!normalized.is_empty()).then_some(((*name).to_owned(), normalized))
            })
            .collect();
        Self {
            tools: vec![
                Arc::new(read),
                Arc::new(bash),
                Arc::new(powershell),
                Arc::new(edit),
                Arc::new(write),
                Arc::new(grep),
                Arc::new(find),
                Arc::new(ls),
            ],
            snippets,
            guidelines,
        }
    }

    /// Registered names in registry order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.tools
            .iter()
            .map(|tool| tool.tool().name.clone())
            .collect()
    }

    /// Look up one registered tool.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn AgentTool>> {
        self.tools
            .iter()
            .find(|tool| tool.tool().name == name)
            .cloned()
    }

    /// Normalized insertion-ordered snippets for every registered tool.
    #[must_use]
    pub fn snippets(&self) -> &[(String, String)] {
        &self.snippets
    }

    /// Normalized insertion-ordered guidelines for every registered tool.
    #[must_use]
    pub fn guidelines(&self) -> &[(String, Vec<String>)] {
        &self.guidelines
    }

    /// Apply a loadout: active tools that remain requested keep their order;
    /// newly active tools append in requested order. Plain unknown names are
    /// ignored; patterns match registered tools. Upstream order
    /// (`_refreshToolRegistry` + `_applyToolLoadout`): exact entries resolve
    /// at their input positions — pattern strings never resolve — and
    /// pattern-matched tools follow in registry order.
    #[must_use]
    pub fn apply_tool_loadout(
        &self,
        current: &[String],
        requested: &[String],
    ) -> Vec<Arc<dyn AgentTool>> {
        let mut names = retained_exact_names(current, requested);
        self.append_exact_names(requested, &mut names);
        self.append_wildcard_matches(requested, &mut names);
        names.iter().filter_map(|name| self.get(name)).collect()
    }

    fn append_exact_names(&self, requested: &[String], names: &mut Vec<String>) {
        for entry in requested {
            if !entry.contains('*') && self.get(entry).is_some() && !names.contains(entry) {
                names.push(entry.clone());
            }
        }
    }

    fn append_wildcard_matches(&self, requested: &[String], names: &mut Vec<String>) {
        let patterns: Vec<String> = requested
            .iter()
            .filter(|entry| entry.contains('*'))
            .cloned()
            .collect();
        if patterns.is_empty() {
            return;
        }
        let matcher = create_tool_name_matcher(&patterns);
        for registered in self.names() {
            if matcher(&registered) && !names.contains(&registered) {
                names.push(registered);
            }
        }
    }
}

fn retained_exact_names(current: &[String], requested: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    for name in current {
        if requested.iter().any(|entry| entry == name) && !names.contains(name) {
            names.push(name.clone());
        }
    }
    names
}

/// Names restored from all system messages of a branch, with default-tool
/// modifiers applied (`_restoreToolsFromTranscript`; extension/MCP parts absent).
#[must_use]
pub fn restored_tool_names(
    branch_entries: &[serde_json::Map<String, Value>],
    modifiers: &[String],
) -> Option<Vec<String>> {
    let mut system_messages = Vec::new();
    for entry in branch_entries {
        if entry.get("type").and_then(Value::as_str) != Some("message") {
            continue;
        }
        let Some(message) = entry.get("message") else {
            continue;
        };
        if message.get("role").and_then(Value::as_str) != Some("system") {
            continue;
        }
        if let Ok(parsed) =
            serde_json::from_value::<ovo_ai::types::message::SystemMessage>(message.clone())
        {
            system_messages.push(Message::System(parsed));
        }
    }
    if system_messages.is_empty() {
        return None;
    }
    let current = get_current_tools(&system_messages)
        .iter()
        .map(|tool| tool.name.clone())
        .collect::<Vec<_>>();
    Some(apply_tool_modifiers(&current, modifiers))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owned(entries: &[&str]) -> Vec<String> {
        entries.iter().map(|entry| (*entry).to_owned()).collect()
    }

    #[test]
    fn tool_list_validation_rejects_mixed_and_pattern_modifiers() {
        assert_eq!(
            validate_tool_list(&owned(&["read", "+bash"])),
            Err(ToolListError::Mixed)
        );
        assert_eq!(
            validate_tool_list(&owned(&["+re*"])),
            Err(ToolListError::PatternModifier("+re*".to_owned()))
        );
        assert!(validate_tool_list(&owned(&["+read", "-bash"])).is_ok());
    }

    #[test]
    fn tool_modifiers_apply_in_order() {
        let base = owned(&["read", "bash"]);
        assert_eq!(
            apply_tool_modifiers(&base, &owned(&["-bash", "+write", "+read"])),
            owned(&["read", "write"])
        );
    }

    #[test]
    fn tool_name_matcher_matches_exact_and_wildcards() {
        let entries = owned(&["read", "mcp_*"]);
        let matcher = create_tool_name_matcher(&entries);
        assert!(matcher("read"));
        assert!(matcher("mcp_server_tool"));
        assert!(!matcher("write"));
    }

    #[test]
    fn registry_exposes_default_tools_in_order() {
        let temp = tempfile::tempdir().expect("tempdir");
        let context = ToolContext::new(
            temp.path().to_path_buf(),
            Arc::new(ovo_tools::LocalExecutor::new()),
        )
        .expect("context");
        let registry = ToolRegistry::new(&context, BashOptions::default());
        assert_eq!(
            registry.names(),
            [
                "read",
                "bash",
                "powershell",
                "edit",
                "write",
                "grep",
                "find",
                "ls"
            ]
            .map(str::to_owned)
        );
    }
}
