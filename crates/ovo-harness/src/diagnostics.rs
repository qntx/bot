// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session-services.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/settings-diagnostics.ts (MIT).
//! Startup diagnostic types (`AgentSessionRuntimeDiagnostic` in
//! agent-session-services.ts) and the `deduplicateDiagnostics` rule
//! (settings-diagnostics.ts).

/// Diagnostic severity, upstream `type: "warning" | "error"`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DiagnosticKind {
    /// `warning`.
    Warning,
    /// `error`.
    Error,
}

impl DiagnosticKind {
    /// Upstream's `type` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// One startup diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Diagnostic {
    /// Severity.
    pub kind: DiagnosticKind,
    /// Message text without the `Error: ` / `Warning: ` prefix.
    pub message: String,
}

impl Diagnostic {
    /// A warning diagnostic.
    #[must_use]
    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            kind: DiagnosticKind::Warning,
            message: message.into(),
        }
    }

    /// An error diagnostic.
    #[must_use]
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            kind: DiagnosticKind::Error,
            message: message.into(),
        }
    }
}

/// `deduplicateDiagnostics`: remove duplicate type/message diagnostics
/// while preserving their first occurrence.
#[must_use]
pub fn deduplicate_diagnostics(diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let mut seen = std::collections::HashSet::new();
    diagnostics
        .into_iter()
        .filter(|diagnostic| seen.insert((diagnostic.kind, diagnostic.message.clone())))
        .collect()
}

/// `collectSettingsDiagnostics`: one warning per drained settings error,
/// `Invalid settings file <path>: <message>` with a path, else
/// `Invalid <scope> settings: <message>`.
#[must_use]
pub fn collect_settings_diagnostics(manager: &mut ovo_config::SettingsManager) -> Vec<Diagnostic> {
    manager
        .drain_errors()
        .into_iter()
        .map(|error| Diagnostic::warning(error.to_string()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedupe_keeps_the_first_occurrence() {
        let diagnostics = vec![
            Diagnostic::warning("a"),
            Diagnostic::error("a"),
            Diagnostic::warning("a"),
            Diagnostic::warning("b"),
        ];
        let out = deduplicate_diagnostics(diagnostics);
        assert_eq!(
            out,
            vec![
                Diagnostic::warning("a"),
                Diagnostic::error("a"),
                Diagnostic::warning("b"),
            ]
        );
    }
}
