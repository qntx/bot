//! `FileRead`: injected file-content access.
//!
//! Library code never touches the filesystem; the host constructs an
//! implementation explicitly (for the process host, the same object as
//! `FileExists`) or injects an in-memory fixture.

use std::collections::HashMap;

/// The credential files this host reads are small JSON or JWT files. Reads
/// are capped before allocation so a hostile or accidental large input cannot
/// exhaust memory.
pub(crate) const MAX_CREDENTIAL_FILE_BYTES: usize = 64 * 1024;

/// File-content access for credentials. Synchronous because the read is
/// one small local file and callers isolate it with `spawn_blocking`.
pub trait FileRead: Send + Sync + std::fmt::Debug {
    /// Read the file at `path`.
    ///
    /// # Errors
    /// The host filesystem error when the file is missing or unreadable.
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>>;
}

/// `NoFileRead`: the conservative default when the host injected no file
/// capability. Every path reports not found.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoFileRead;

impl FileRead for NoFileRead {
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>> {
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no file-read capability for {path}"),
        ))
    }
}

/// `MapFileRead`: an in-memory fixture keyed by exact path.
#[derive(Clone, Default)]
pub struct MapFileRead {
    values: HashMap<String, Vec<u8>>,
}

impl std::fmt::Debug for MapFileRead {
    /// File contents can be credentials — print path names only.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapFileRead")
            .field("values", &self.values.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl MapFileRead {
    /// Fixture from path/content pairs.
    pub fn new(values: impl IntoIterator<Item = (String, Vec<u8>)>) -> Self {
        Self {
            values: values.into_iter().collect(),
        }
    }
}

impl FileRead for MapFileRead {
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>> {
        self.values.get(path).cloned().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no such file: {path}"),
            )
        })
    }
}
