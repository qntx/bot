//! Resource loading: frontmatter, prompt templates, skills, and context
//! files (part 2 lands module by module).

use std::path::PathBuf;

pub mod frontmatter;
pub mod skills;
pub mod templates;

/// Every resource file read is capped at 4 MiB.
///
/// A larger file is a read error handled like upstream's read error for
/// that kind (stricter than upstream, which has no bound — design.md
/// "Security and robustness").
pub const MAX_RESOURCE_BYTES: u64 = 4 * 1024 * 1024;

/// The collision record of a name already taken by an earlier source.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Collision {
    /// Always `"skill"` here; upstream shares the shape across resources.
    pub resource_type: String,
    /// The colliding name.
    pub name: String,
    /// The path that keeps the name.
    pub winner_path: PathBuf,
    /// The path that loses it.
    pub loser_path: PathBuf,
}

/// A resource loading diagnostic.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ResourceDiagnostic {
    /// `warning` or `collision`, upstream's `type` field.
    pub kind: ResourceDiagnosticKind,
    /// The message text.
    pub message: String,
    /// The path the diagnostic belongs to.
    pub path: PathBuf,
    /// Collision details when `kind` is `Collision`.
    pub collision: Option<Collision>,
}

/// Upstream's diagnostic `type` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceDiagnosticKind {
    /// A non-fatal problem.
    Warning,
    /// A name collision; the earlier source wins.
    Collision,
}

impl ResourceDiagnostic {
    /// A warning diagnostic.
    #[must_use]
    pub const fn warning(message: String, path: PathBuf) -> Self {
        Self {
            kind: ResourceDiagnosticKind::Warning,
            message,
            path,
            collision: None,
        }
    }
}

impl ResourceDiagnosticKind {
    /// Upstream's `type` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Collision => "collision",
        }
    }
}
