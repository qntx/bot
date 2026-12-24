use crate::{ExtensionError, ExtensionKind};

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

/// Private staging area borrowed only for the duration of registration.
#[derive(Debug)]
pub struct Registrar {
    pub(super) owner: String,
    pub(super) source: ExtensionKind,
    pub(super) flags: Vec<Contribution<Flag>>,
}

impl Registrar {
    pub(super) fn new(owner: &str, source: ExtensionKind) -> Self {
        Self {
            owner: owner.into(),
            source,
            flags: Vec::new(),
        }
    }

    /// Declare a flag.
    ///
    /// # Errors
    /// A typed flag always has a valid default.
    pub fn register_flag(&mut self, flag: Flag) -> Result<(), ExtensionError> {
        self.flags.push(Contribution {
            owner: self.owner.clone(),
            source: self.source,
            name: flag.name.clone(),
            value: flag,
        });
        Ok(())
    }
}
