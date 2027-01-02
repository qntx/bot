// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/mcp-servers.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/sdk.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/tools/index.ts (MIT).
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

/// Tool selection option (`--tools` / `--no-tools` / `--no-builtin-tools`).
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
    /// Disable built-in default tools while keeping contributed extension tools active.
    NoBuiltin,
    /// Apply `+name`/`-name` modifiers against an empty built-in base.
    NoBuiltinModify(Vec<String>),
    /// No tools (`--no-tools`).
    None,
}

/// Invalid tool-list syntax — upstream's `getToolListError` text.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ToolListError {
    /// The validation message.
    #[error("{0}")]
    Message(String),
}

/// Build a typed tools option from CLI-style entries. `no_tools`
/// overrides both `entries` and `no_builtin_tools`.
///
/// # Errors
/// Returns [`ToolListError`] for invalid modifier use.
pub fn parse_tools_option(
    entries: Option<Vec<String>>,
    no_tools: bool,
    no_builtin_tools: bool,
) -> Result<ToolsOption, ToolListError> {
    if no_tools {
        return Ok(ToolsOption::None);
    }
    let Some(entries) = entries else {
        return Ok(if no_builtin_tools {
            ToolsOption::NoBuiltin
        } else {
            ToolsOption::Default
        });
    };
    if let Some(error) = ovo_config::settings::tool_list_error(&entries) {
        return Err(ToolListError::Message(error));
    }
    if entries
        .iter()
        .any(|entry| ovo_config::settings::is_tool_modifier(entry))
    {
        Ok(if no_builtin_tools {
            ToolsOption::NoBuiltinModify(entries)
        } else {
            ToolsOption::Modify(entries)
        })
    } else {
        Ok(ToolsOption::Allow(entries))
    }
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

/// Initial selected names for a tools option over the `defaultTools` base.
///
/// sdk.ts L283: the setting replaces `DEFAULT_TOOL_NAMES`, and modifiers
/// apply to it. Patterns are preserved here; the loadout resolves them
/// against registered tools.
///
/// # Errors
/// Returns [`ToolListError`] for invalid lists.
pub fn selected_tool_names(
    option: &ToolsOption,
    settings_default: Option<&[String]>,
) -> Result<Vec<String>, ToolListError> {
    let base: Vec<String> = settings_default.map_or_else(
        || {
            ovo_config::settings::DEFAULT_TOOL_NAMES
                .iter()
                .map(|s| (*s).to_owned())
                .collect()
        },
        <[String]>::to_vec,
    );
    match option {
        ToolsOption::Default => Ok(base),
        ToolsOption::NoBuiltin | ToolsOption::None => Ok(Vec::new()),
        ToolsOption::Allow(entries) => {
            if let Some(error) = ovo_config::settings::tool_list_error(entries) {
                return Err(ToolListError::Message(error));
            }
            Ok(entries.clone())
        }
        ToolsOption::Modify(entries) => {
            if let Some(error) = ovo_config::settings::tool_list_error(entries) {
                return Err(ToolListError::Message(error));
            }
            Ok(ovo_config::settings::apply_tool_modifiers(&base, entries))
        }
        ToolsOption::NoBuiltinModify(entries) => {
            if let Some(error) = ovo_config::settings::tool_list_error(entries) {
                return Err(ToolListError::Message(error));
            }
            Ok(ovo_config::settings::apply_tool_modifiers(&[], entries))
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
        ToolsOption::Modify(entries) | ToolsOption::NoBuiltinModify(entries) => entries.clone(),
        _ => Vec::new(),
    }
}

/// Registry of the eight built-in tools in upstream order
/// (`createAllToolDefinitions`: read, bash, powershell, edit, write, grep,
/// find, ls) plus extension-contributed tools.
pub struct ToolRegistry {
    tools: Vec<Arc<dyn AgentTool>>,
    extension_names: Vec<String>,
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
            extension_names: Vec::new(),
            snippets,
            guidelines,
        }
    }

    /// Overlay extension-contributed tools. Same-name tools override built-ins silently.
    pub fn with_extension_tools(&mut self, tools: Vec<Arc<dyn AgentTool>>) {
        for tool in tools {
            let name = tool.tool().name.clone();
            if let Some(slot) = self.tools.iter_mut().find(|old| old.tool().name == name) {
                *slot = tool;
            } else {
                self.tools.push(tool);
            }
            if !self.extension_names.contains(&name) {
                self.extension_names.push(name);
            }
        }
    }

    /// Extension-contributed tool names in registration order.
    #[must_use]
    pub fn extension_names(&self) -> &[String] {
        &self.extension_names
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

    /// Apply a loadout (`_applyToolLoadout`): active tools that remain
    /// requested keep their order; newly active exact names append in
    /// requested order. Unknown names and pattern strings never resolve here —
    /// upstream expands patterns only while refreshing a registry governed by
    /// the explicit `--tools` allowlist.
    #[must_use]
    pub fn apply_tool_loadout(
        &self,
        current: &[String],
        requested: &[String],
    ) -> Vec<Arc<dyn AgentTool>> {
        let mut names = retained_exact_names(current, requested);
        self.append_exact_names(requested, &mut names);
        names.iter().filter_map(|name| self.get(name)).collect()
    }

    /// The registry-order additions an explicit `--tools` allowlist
    /// activates (`_refreshToolRegistry`): every registered name it matches,
    /// including names matched through wildcard entries.
    #[must_use]
    pub fn allowlist_additions(
        &self,
        entries: &[String],
        requested: &[String],
        excluded: &dyn Fn(&str) -> bool,
    ) -> Vec<String> {
        let allowed = create_tool_name_matcher(entries);
        self.names()
            .into_iter()
            .filter(|registered| {
                allowed(registered) && !excluded(registered) && !requested.contains(registered)
            })
            .collect()
    }

    fn append_exact_names(&self, requested: &[String], names: &mut Vec<String>) {
        for entry in requested {
            if !entry.contains('*') && self.get(entry).is_some() && !names.contains(entry) {
                names.push(entry.clone());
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
    Some(ovo_config::settings::apply_tool_modifiers(
        &current, modifiers,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owned(entries: &[&str]) -> Vec<String> {
        entries.iter().map(|entry| (*entry).to_owned()).collect()
    }

    #[test]
    fn parse_tools_option_classifies_defaults_allow_modify_none_and_errors() {
        assert_eq!(
            parse_tools_option(None, false, false),
            Ok(ToolsOption::Default)
        );
        assert_eq!(
            parse_tools_option(None, false, true),
            Ok(ToolsOption::NoBuiltin)
        );
        assert_eq!(
            parse_tools_option(Some(owned(&["read"])), true, true),
            Ok(ToolsOption::None)
        );
        assert_eq!(
            parse_tools_option(Some(owned(&["read", "mcp_*"])), false, false),
            Ok(ToolsOption::Allow(owned(&["read", "mcp_*"])))
        );
        assert_eq!(
            parse_tools_option(Some(owned(&["+write", "-bash"])), false, false),
            Ok(ToolsOption::Modify(owned(&["+write", "-bash"])))
        );
        assert_eq!(
            parse_tools_option(Some(owned(&["+ext"])), false, true),
            Ok(ToolsOption::NoBuiltinModify(owned(&["+ext"])))
        );
        assert_eq!(
            parse_tools_option(Some(owned(&["read", "+bash"])), false, false),
            Err(ToolListError::Message(String::from(
                "tool names cannot be mixed with +name or -name entries"
            )))
        );
        assert_eq!(
            parse_tools_option(Some(owned(&["+re*"])), false, false),
            Err(ToolListError::Message(String::from(
                "+name and -name entries take exact tool names, not patterns: +re*"
            )))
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
