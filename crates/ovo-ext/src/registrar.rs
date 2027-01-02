use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use ovo_agent::AgentTool;
use ovo_ai::provider::BoxFuture;
use serde_json::Value;

use crate::runner::Listener;
use crate::{CommandContext, ExtensionError, ExtensionKind, Handler, Subscription, ToolDefinition};

/// A resolved registration and its provenance.
#[derive(Debug)]
pub struct Contribution<T> {
    /// Stable factory id.
    pub owner: String,
    /// Factory source.
    pub source: ExtensionKind,
    /// Lookup key after conflict resolution.
    pub name: String,
    /// Original declaration.
    pub value: T,
}

/// Command-line flag declaration.
#[derive(Debug)]
pub struct Flag {
    /// Flag name.
    pub name: String,
    /// Help text.
    pub description: Option<String>,
    /// Type and optional default.
    pub kind: FlagKind,
}

/// Flag type with a matching default.
#[derive(Debug, Eq, PartialEq)]
pub enum FlagKind {
    /// Boolean switch.
    Boolean(Option<bool>),
    /// String argument.
    String(Option<String>),
}

/// Raw CLI token value captured before extension flag declarations resolve.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PendingFlagValue {
    /// Bare `--flag` without a value token.
    Present,
    /// `--flag value` or `--flag=value`.
    Value(String),
}

/// Pending long CLI flag queued for resolution after extension registration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PendingFlag {
    /// Flag name without the leading `--`.
    pub name: String,
    /// Raw token value.
    pub value: PendingFlagValue,
}

/// Resolved extension flag value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FlagValue {
    /// Boolean flag state.
    Bool(bool),
    /// String flag value.
    String(String),
}

/// Failure while resolving pending CLI flags against winning registrations.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum FlagError {
    /// A string-typed extension flag was provided without a value.
    #[error("Extension flag \"--{name}\" requires a value")]
    MissingValue {
        /// Registered flag name without the leading `--`.
        name: String,
    },
    /// One or more long options did not match any winning extension flag.
    #[error("{}", format_unknown_flags(names))]
    Unknown {
        /// Deduplicated unknown flag names in first-seen order.
        names: Vec<String>,
    },
}

fn format_unknown_flags(names: &[String]) -> String {
    if let [single] = names {
        format!("Unknown option: --{single}")
    } else {
        let formatted = names
            .iter()
            .map(|name| format!("--{name}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("Unknown options: {formatted}")
    }
}

/// Slash command callback receiving argument text and a live command context.
pub type CommandHandler = Arc<
    dyn Fn(String, CommandContext) -> BoxFuture<'static, Result<(), ExtensionError>> + Send + Sync,
>;

/// Slash command declaration.
pub struct Command {
    /// Requested name before collision resolution.
    pub name: String,
    /// Help text.
    pub description: Option<String>,
    /// Invoked by the host.
    pub handler: CommandHandler,
}

impl fmt::Debug for Command {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Command")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// Declarative output for host rendering.
#[derive(Debug, PartialEq, Eq)]
pub enum View {
    /// Plain text.
    Text(String),
    /// A sequence of lines.
    Lines(Vec<String>),
}

/// Converts a custom message or entry payload to display data.
pub type Renderer = fn(&Value) -> View;

#[derive(Default)]
pub(super) struct Registrations {
    pub listeners: Vec<Listener>,
    pub tools: Vec<Contribution<ToolDefinition>>,
    pub flags: Vec<Contribution<Flag>>,
    pub commands: Vec<Contribution<Command>>,
    pub messages: Vec<Contribution<Renderer>>,
    pub entries: Vec<Contribution<Renderer>>,
}

/// Staging area borrowed only for the duration of registration.
pub struct Registrar {
    pub(super) owner: String,
    source: ExtensionKind,
    batch: Registrations,
}

impl fmt::Debug for Registrar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registrar")
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the public registrar contract returns Result for all named declarations"
)]
impl Registrar {
    pub(super) fn new(owner: &str, source: ExtensionKind) -> Self {
        Self {
            owner: owner.into(),
            source,
            batch: Registrations::default(),
        }
    }

    fn named<T>(&self, name: String, value: T) -> Contribution<T> {
        Contribution {
            owner: self.owner.clone(),
            source: self.source,
            name,
            value,
        }
    }

    /// Subscribe in registration order. Dropping the handle keeps the listener active.
    pub fn on(&mut self, handler: Handler) -> Subscription {
        let (listener, subscription) = Listener::new(self.owner.clone(), self.source, handler);
        self.batch.listeners.push(listener);
        subscription
    }

    /// Register a callable tool.
    ///
    /// # Errors
    /// Requires a root `"type": "object"` constraint on tool arguments.
    pub fn register_tool(&mut self, tool: Arc<dyn AgentTool>) -> Result<(), ExtensionError> {
        self.register_tool_definition(ToolDefinition::from_agent_tool(tool))
    }

    /// Register a callable tool with extension metadata and loadout hooks.
    ///
    /// # Errors
    /// Requires a root `"type": "object"` constraint on tool arguments.
    pub fn register_tool_definition(
        &mut self,
        definition: ToolDefinition,
    ) -> Result<(), ExtensionError> {
        let declaration = definition.tool.tool();
        if declaration.parameters.get("type").and_then(Value::as_str) != Some("object") {
            return Err(ExtensionError::InvalidSchema);
        }
        let item = self.named(declaration.name.clone(), definition);
        insert(&mut self.batch.tools, item);
        Ok(())
    }

    /// Register a slash command.
    ///
    /// # Errors
    /// Rejects an empty name.
    pub fn register_command(&mut self, command: Command) -> Result<(), ExtensionError> {
        if command.name.is_empty() {
            return Err(ExtensionError::EmptyCommand);
        }
        let item = self.named(command.name.clone(), command);
        insert(&mut self.batch.commands, item);
        Ok(())
    }

    /// Declare a flag.
    ///
    /// # Errors
    /// Typed declarations are infallible.
    pub fn register_flag(&mut self, flag: Flag) -> Result<(), ExtensionError> {
        let item = self.named(flag.name.clone(), flag);
        insert(&mut self.batch.flags, item);
        Ok(())
    }

    /// Render a custom message type.
    ///
    /// # Errors
    /// Typed declarations are infallible.
    pub fn register_message_renderer(
        &mut self,
        key: String,
        render: Renderer,
    ) -> Result<(), ExtensionError> {
        let item = self.named(key, render);
        insert(&mut self.batch.messages, item);
        Ok(())
    }

    /// Render a custom entry type.
    ///
    /// # Errors
    /// Typed declarations are infallible.
    pub fn register_entry_renderer(
        &mut self,
        key: String,
        render: Renderer,
    ) -> Result<(), ExtensionError> {
        let item = self.named(key, render);
        insert(&mut self.batch.entries, item);
        Ok(())
    }
}

fn insert<T>(items: &mut Vec<Contribution<T>>, item: Contribution<T>) {
    if let Some(slot) = items.iter_mut().find(|old| old.name == item.name) {
        *slot = item;
    } else {
        items.push(item);
    }
}

fn overlaps<T>(a: &[Contribution<T>], b: &[Contribution<T>]) -> bool {
    a.iter()
        .any(|item| b.iter().any(|other| item.name == other.name))
}

fn first_wins<T>(items: &mut Vec<Contribution<T>>) {
    let mut seen = HashSet::new();
    items.retain(|item| seen.insert(item.name.clone()));
}

impl Registrations {
    pub(super) fn resolve(staged: Vec<Registrar>, diagnostics: &mut Vec<ExtensionError>) -> Self {
        // Even a later non-replaceable built-in can displace an earlier one.
        let displaced = staged
            .iter()
            .map(|r| {
                r.source == ExtensionKind::Replaceable
                    && staged.iter().any(|other| {
                        other.source != ExtensionKind::Replaceable
                            && (overlaps(&r.batch.tools, &other.batch.tools)
                                || overlaps(&r.batch.flags, &other.batch.flags)
                                || overlaps(&r.batch.commands, &other.batch.commands))
                    })
            })
            .collect::<Vec<_>>();
        let mut result = Self::default();
        for (r, skip) in staged.into_iter().zip(displaced) {
            if skip {
                diagnostics.push(ExtensionError::Replaced.at(&r.owner, "register"));
                continue;
            }
            result.listeners.extend(r.batch.listeners);
            result.tools.extend(r.batch.tools);
            result.flags.extend(r.batch.flags);
            result.commands.extend(r.batch.commands);
            result.messages.extend(r.batch.messages);
            result.entries.extend(r.batch.entries);
        }
        let mut owners = HashMap::<String, String>::new();
        result.tools.retain(|tool| {
            if let Some(winner) = owners.get(&tool.name) {
                diagnostics.push(
                    ExtensionError::ToolConflict {
                        name: tool.name.clone(),
                        winner: winner.clone(),
                    }
                    .at(&tool.owner, "register"),
                );
                return false;
            }
            owners.insert(tool.name.clone(), tool.owner.clone());
            true
        });
        first_wins(&mut result.flags);
        first_wins(&mut result.messages);
        first_wins(&mut result.entries);
        number_commands(&mut result.commands);
        result
    }
}

fn number_commands(commands: &mut [Contribution<Command>]) {
    let mut counts = HashMap::new();
    for command in &*commands {
        *counts.entry(command.name.clone()).or_insert(0_usize) += 1;
    }
    let mut taken = HashSet::new();
    // `taken` only grows, so every `base:j` through the last assigned suffix stays occupied.
    let mut seen = HashMap::new();
    for command in commands {
        let base = &command.value.name;
        let last = seen.entry(base).or_insert(0_usize);
        let mut suffix = *last + 1;
        if counts.get(base) != Some(&1) {
            command.name = format!("{base}:{suffix}");
        }
        while !taken.insert(command.name.clone()) {
            suffix += 1;
            command.name = format!("{base}:{suffix}");
        }
        *last = suffix;
    }
}
