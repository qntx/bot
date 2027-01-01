// Ported from earendil-works/pi packages/coding-agent/src/core/slash-commands.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-mode.ts (MIT).
//! `core/slash-commands.ts` — the built-in slash-command catalog and the
//! RPC `get_commands` assembly (rpc-mode.ts L689-L720).

use super::skills::Skill;
use super::source_info::SourceInfo;
use super::templates::PromptTemplate;

/// `SlashCommandSource`: what kind of resource backs the command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "lowercase")]
pub enum SlashCommandSource {
    /// A registered extension command (extensions arrive with M5).
    Extension,
    /// A prompt template.
    Prompt,
    /// A skill, invoked as `skill:<name>`.
    Skill,
}

impl SlashCommandSource {
    /// The wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Extension => "extension",
            Self::Prompt => "prompt",
            Self::Skill => "skill",
        }
    }
}

/// `SlashCommandInfo` (slash-commands.ts L5-L10): one assembled command
/// of the RPC `get_commands` response.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SlashCommandInfo {
    /// Command name without the leading slash.
    pub name: String,
    /// Human-readable description; absent only for extension commands
    /// that declare none.
    pub description: Option<String>,
    /// What kind of command this is.
    pub source: SlashCommandSource,
    /// Provenance of the owning resource.
    pub source_info: SourceInfo,
}

impl SlashCommandInfo {
    /// The `RpcSlashCommand` wire object in upstream's key order:
    /// `name`, `description` when present, `source`, `sourceInfo`.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut object = serde_json::Map::new();
        object.insert(
            String::from("name"),
            serde_json::Value::String(self.name.clone()),
        );
        if let Some(description) = &self.description {
            object.insert(
                String::from("description"),
                serde_json::Value::String(description.clone()),
            );
        }
        object.insert(
            String::from("source"),
            serde_json::Value::String(self.source.as_str().to_owned()),
        );
        object.insert(
            String::from("sourceInfo"),
            serde_json::Value::Object(self.source_info.to_json()),
        );
        object
    }
}

/// `BuiltinSlashCommand` (slash-commands.ts L12-L16): the catalog entry
/// shape. The built-in catalog serves the interactive mode; it is not
/// part of the RPC `get_commands` response (upstream deliberate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinSlashCommand {
    /// Command name without the leading slash.
    pub name: &'static str,
    /// Human-readable description.
    pub description: &'static str,
    /// Argument hint for the completion UI.
    pub argument_hint: Option<&'static str>,
}

/// `BUILTIN_SLASH_COMMANDS` (slash-commands.ts L18-L43), verbatim.
///
/// The catalog keeps `Quit pi`: upstream interpolates its own app name
/// and the catalog is upstream data the way the system-prompt preamble
/// is. `/llama` and `/mcp` are built-in extension commands and are not
/// in the array, upstream deliberate.
pub const BUILTIN_SLASH_COMMANDS: &[BuiltinSlashCommand] = &[
    BuiltinSlashCommand {
        name: "settings",
        description: "Open settings menu",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "model",
        description: "Select model (opens selector UI)",
        argument_hint: Some("<provider/model>"),
    },
    BuiltinSlashCommand {
        name: "tree",
        description: "Navigate session tree (switch branches)",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "thinking",
        description: "Set thinking level",
        argument_hint: Some("<level>"),
    },
    BuiltinSlashCommand {
        name: "scoped-models",
        description: "Enable/disable models for Ctrl+P cycling",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "export",
        description: "Export session (HTML default, or specify path: .html/.jsonl)",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "import",
        description: "Import a JSONL session, preserving its ID and working directory",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "share",
        description: "Share session via a Radius artifact or a GitHub gist",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "bug",
        description: "Report a bug to the Pi developers",
        argument_hint: Some("<description>"),
    },
    BuiltinSlashCommand {
        name: "copy",
        description: "Copy last agent message to clipboard",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "name",
        description: "Set session display name",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "session",
        description: "Show session info and stats",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "changelog",
        description: "Show changelog entries",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "hotkeys",
        description: "Show all keyboard shortcuts",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "fork",
        description: "Create a new fork from a previous user message",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "clone",
        description: "Duplicate the current session at the current position",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "trust",
        description: "Save project trust decision for future sessions",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "login",
        description: "Configure provider authentication",
        argument_hint: Some("<provider>"),
    },
    BuiltinSlashCommand {
        name: "logout",
        description: "Remove provider authentication",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "new",
        description: "Start a new session",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "compact",
        description: "Manually compact the session context",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "resume",
        description: "Resume another session",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "reload",
        description: "Reload keybindings, extensions, skills, prompts, themes, and context files",
        argument_hint: None,
    },
    BuiltinSlashCommand {
        name: "quit",
        description: "Quit pi",
        argument_hint: None,
    },
];

/// One registered extension command, as upstream's `getRegisteredCommands()`
/// reports it.
///
/// Extensions arrive with M5; the assembly takes the slice so the
/// ordering rule is written once and stays correct when they land.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ExtensionCommand {
    /// The name the command is invoked by.
    pub invocation_name: String,
    /// Human-readable description, when the extension declared one.
    pub description: Option<String>,
    /// Provenance of the owning extension resource.
    pub source_info: SourceInfo,
}

impl ExtensionCommand {
    /// One registered extension command with the provenance of its owning
    /// extension resource.
    #[must_use]
    pub const fn new(
        invocation_name: String,
        description: Option<String>,
        source_info: SourceInfo,
    ) -> Self {
        Self {
            invocation_name,
            description,
            source_info,
        }
    }
}

/// The `get_commands` assembly (rpc-mode.ts L694-L718).
///
/// Extension commands first, then prompt templates, then skills as
/// `skill:<name>`. The built-in catalog is not part of the result,
/// upstream deliberate — its consumer is the interactive mode.
#[must_use]
pub fn assemble_rpc_commands(
    extension_commands: &[ExtensionCommand],
    prompt_templates: &[PromptTemplate],
    skills: &[Skill],
) -> Vec<SlashCommandInfo> {
    let mut commands = Vec::new();
    for command in extension_commands {
        commands.push(SlashCommandInfo {
            name: command.invocation_name.clone(),
            description: command.description.clone(),
            source: SlashCommandSource::Extension,
            source_info: command.source_info.clone(),
        });
    }
    for template in prompt_templates {
        commands.push(SlashCommandInfo {
            name: template.name.clone(),
            description: Some(template.description.clone()),
            source: SlashCommandSource::Prompt,
            source_info: template.source_info.clone(),
        });
    }
    for skill in skills {
        commands.push(SlashCommandInfo {
            name: format!("skill:{}", skill.name),
            description: Some(skill.description.clone()),
            source: SlashCommandSource::Skill,
            source_info: skill.source_info.clone(),
        });
    }
    commands
}
