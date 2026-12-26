//! `FileExists`: injected file-existence access.
//!
//! (`AuthContext.fileExists` in upstream terms.) Library code never
//! touches the filesystem; the host constructs [`ProcessFileExists`]
//! explicitly or injects a [`MapFileExists`] fixture.

use std::collections::HashSet;

/// File-existence access for auth resolution. Synchronous because the
/// check is a `stat` and resolution is not a hot path; upstream's
/// `fs.access` answers the same question.
pub trait FileExists: Send + Sync + std::fmt::Debug {
    /// `fileExists(path)` — leading `~` expands to the home directory
    /// by naive prefix replacement, exactly as upstream's default auth
    /// context does (`os.homedir() + path.slice(1)`); `false` on any
    /// error.
    fn file_exists(&self, path: &str) -> bool;
}

/// Upstream's tilde expansion: a leading `~` — alone or not — becomes
/// the home directory plus the remainder (`~user` is not shell syntax
/// here; upstream replaces the prefix blindly).
#[must_use]
pub fn expand_tilde(path: &str, home: &str) -> String {
    path.strip_prefix('~')
        .map_or_else(|| path.to_owned(), |rest| format!("{home}{rest}"))
}

/// `MapFileExists`: a fixture of the paths that exist.
#[derive(Clone, Default)]
pub struct MapFileExists {
    present: HashSet<String>,
}

impl std::fmt::Debug for MapFileExists {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapFileExists")
            .field("present", &self.present)
            .finish()
    }
}

impl MapFileExists {
    /// Fixture from the paths that exist.
    pub fn new(values: impl IntoIterator<Item = String>) -> Self {
        Self {
            present: values.into_iter().collect(),
        }
    }
}

impl FileExists for MapFileExists {
    fn file_exists(&self, path: &str) -> bool {
        self.present.contains(path)
    }
}

/// `ProcessFileExists`: checks and reads the real filesystem, expanding
/// `~` against the process home directory. The only filesystem
/// implementation inside the library — the host constructs it explicitly.
#[cfg(feature = "host")]
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessFileExists;

#[cfg(feature = "host")]
impl FileExists for ProcessFileExists {
    fn file_exists(&self, path: &str) -> bool {
        let resolved = if path.starts_with('~') {
            std::env::home_dir().map_or_else(
                || path.to_owned(),
                |home| expand_tilde(path, &home.to_string_lossy()),
            )
        } else {
            path.to_owned()
        };
        std::fs::exists(resolved).unwrap_or(false)
    }
}

#[cfg(feature = "host")]
impl crate::auth::file_read::FileRead for ProcessFileExists {
    fn open_file(&self, path: &str) -> std::io::Result<Box<dyn std::io::Read + '_>> {
        let resolved = if path.starts_with('~') {
            std::env::home_dir().map_or_else(
                || path.to_owned(),
                |home| expand_tilde(path, &home.to_string_lossy()),
            )
        } else {
            path.to_owned()
        };
        let metadata = std::fs::metadata(&resolved)?;
        if !metadata.file_type().is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a regular file",
            ));
        }
        Ok(Box::new(std::fs::File::open(resolved)?))
    }
}
