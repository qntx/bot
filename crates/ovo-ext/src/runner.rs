use std::fmt;
use std::sync::Arc;

use ovo_agent::AgentTool;

use crate::registrar::Registrations;
use crate::{
    Command, Contribution, Extension, ExtensionError, ExtensionKind, Flag, Registrar, Renderer,
};

/// One session's committed extension registrations.
pub struct Runner {
    registrations: Registrations,
    diagnostics: Vec<ExtensionError>,
}

impl fmt::Debug for Runner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runner")
            .field("diagnostics", &self.diagnostics)
            .finish_non_exhaustive()
    }
}

impl Runner {
    /// Await linked factories in host order, then built-ins in host order.
    pub async fn load(items: Vec<Arc<dyn Extension>>) -> Self {
        Self::load_with_disabled(items, &[]).await
    }

    /// Skip the named built-ins before invoking any of their factory code.
    pub async fn load_with_disabled(mut items: Vec<Arc<dyn Extension>>, disabled: &[&str]) -> Self {
        items.sort_by_key(|item| item.kind() != ExtensionKind::Linked);
        let mut diagnostics = Vec::new();
        let mut staged = Vec::new();
        for item in items {
            if item.kind() != ExtensionKind::Linked && disabled.contains(&item.id()) {
                continue;
            }
            let mut r = Registrar::new(item.id(), item.kind());
            match item.register(&mut r).await {
                Ok(()) => staged.push(r),
                Err(error) => diagnostics.push(error.at(&r.owner, "register")),
            }
        }
        Self {
            registrations: Registrations::resolve(staged, &mut diagnostics),
            diagnostics,
        }
    }

    /// Registration failures and conflict warnings.
    #[must_use]
    pub fn diagnostics(&self) -> &[ExtensionError] {
        &self.diagnostics
    }

    /// Winning tools in load order.
    #[must_use]
    pub fn tools(&self) -> &[Contribution<Arc<dyn AgentTool>>] {
        &self.registrations.tools
    }

    /// Commands keyed by resolved invocation name.
    #[must_use]
    pub fn commands(&self) -> &[Contribution<Command>] {
        &self.registrations.commands
    }

    /// Winning flags in load order.
    #[must_use]
    pub fn flags(&self) -> &[Contribution<Flag>] {
        &self.registrations.flags
    }

    /// Custom message renderers by type.
    #[must_use]
    pub fn message_renderers(&self) -> &[Contribution<Renderer>] {
        &self.registrations.messages
    }

    /// Custom entry renderers by type.
    #[must_use]
    pub fn entry_renderers(&self) -> &[Contribution<Renderer>] {
        &self.registrations.entries
    }
}
