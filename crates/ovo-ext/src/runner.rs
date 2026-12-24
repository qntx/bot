use std::sync::Arc;

use crate::{Contribution, Extension, ExtensionError, ExtensionKind, Flag, Registrar};

/// One session's committed extension registrations.
#[derive(Debug, Default)]
pub struct Runner {
    flags: Vec<Contribution<Flag>>,
    diagnostics: Vec<ExtensionError>,
}

impl Runner {
    /// Await linked factories in host order, then built-ins in host order.
    pub async fn load(mut items: Vec<Arc<dyn Extension>>) -> Self {
        items.sort_by_key(|item| item.kind() != ExtensionKind::Linked);
        let mut runner = Self::default();
        for item in items {
            let mut staged = Registrar::new(item.id(), item.kind());
            match item.register(&mut staged).await {
                Ok(()) => runner.flags.extend(staged.flags),
                Err(error) => runner.diagnostics.push(error.at(&staged.owner, "register")),
            }
        }
        runner
    }

    /// Load failures in discovery order.
    #[must_use]
    pub fn diagnostics(&self) -> &[ExtensionError] {
        &self.diagnostics
    }

    /// Registered flags in load order.
    #[must_use]
    pub fn flags(&self) -> &[Contribution<Flag>] {
        &self.flags
    }
}
