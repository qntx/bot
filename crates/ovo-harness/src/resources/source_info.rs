// Ported from earendil-works/pi packages/coding-agent/src/core/prompt-templates.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/source-info.ts (MIT).
//! `core/source-info.ts` — the provenance record of a loaded resource,
//! limited to the file-backed shapes the ovo loader produces (no package
//! or extension sources, which arrive with M5).

use std::path::Path;

/// `SourceScope`: where the resource root lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "lowercase")]
pub enum SourceScope {
    /// Under the agent directory (`createSyntheticSourceInfo` default is
    /// `temporary`, so every loader passes its scope explicitly).
    User,
    /// Under the project's configuration directory.
    Project,
    /// An explicit path outside both roots.
    Temporary,
}

impl SourceScope {
    /// The wire string (`user`/`project`/`temporary`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Project => "project",
            Self::Temporary => "temporary",
        }
    }
}

/// `SourceOrigin`: file-backed resources load top-level; the package
/// origin belongs to the package manager ovo does not have yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "kebab-case")]
pub enum SourceOrigin {
    /// Loaded from a direct path rather than a package.
    TopLevel,
}

impl SourceOrigin {
    /// The wire string (`top-level`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TopLevel => "top-level",
        }
    }
}

/// `SourceInfo` (source-info.ts): the provenance record the RPC
/// `get_commands` assembly attaches to every command.
///
/// `path` and `base_dir` are strings because the wire format is stringly
/// typed; they hold the lossy form of the loader's paths.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SourceInfo {
    /// The resource file path as loaded.
    pub path: String,
    /// The loading source; `local` for every file-backed resource.
    pub source: String,
    /// Which root the resource loaded under.
    pub scope: SourceScope,
    /// Always top-level until packages exist.
    pub origin: SourceOrigin,
    /// The base directory the loader assigns (skill root, prompts root,
    /// or the file's parent for explicit paths).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_dir: Option<String>,
    /// Package changelog path — never present without packages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changelog_path: Option<String>,
}

impl SourceInfo {
    /// `createSyntheticSourceInfo` for the loader shapes: file-backed,
    /// `local`, top-level, with the scope and base directory the load
    /// context decides.
    #[must_use]
    pub fn local(path: &Path, scope: SourceScope, base_dir: Option<&Path>) -> Self {
        Self {
            path: path.to_string_lossy().into_owned(),
            source: String::from("local"),
            scope,
            origin: SourceOrigin::TopLevel,
            base_dir: base_dir.map(|dir| dir.to_string_lossy().into_owned()),
            changelog_path: None,
        }
    }

    /// The wire JSON object in upstream's key order: `path`, `source`,
    /// `scope`, `origin`, then `baseDir`/`changelogPath` when present.
    /// `undefined` fields drop out of `JSON.stringify` exactly like the
    /// absent key here.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut object = serde_json::Map::new();
        object.insert(
            String::from("path"),
            serde_json::Value::String(self.path.clone()),
        );
        object.insert(
            String::from("source"),
            serde_json::Value::String(self.source.clone()),
        );
        object.insert(
            String::from("scope"),
            serde_json::Value::String(self.scope.as_str().to_owned()),
        );
        object.insert(
            String::from("origin"),
            serde_json::Value::String(self.origin.as_str().to_owned()),
        );
        if let Some(base_dir) = &self.base_dir {
            object.insert(
                String::from("baseDir"),
                serde_json::Value::String(base_dir.clone()),
            );
        }
        if let Some(changelog_path) = &self.changelog_path {
            object.insert(
                String::from("changelogPath"),
                serde_json::Value::String(changelog_path.clone()),
            );
        }
        object
    }
}

/// `isUnderPath` (prompt-templates.ts): the target equals the root or
/// starts with it plus a separator, both already resolved.
/// `Path::starts_with` is component-wise, so it carries both the equality
/// and the separator boundary exactly.
#[must_use]
pub(crate) fn is_under_path(target: &Path, root: &Path) -> bool {
    target.starts_with(root)
}
