//! `FileRead`: injected file-content access.
//!
//! Library code never touches the filesystem; the host constructs an
//! implementation explicitly (for the process host, the same object as
//! `FileExists`) or injects an in-memory fixture.

use std::collections::HashMap;
use std::io::{self, Read};

/// Synchronous credential access. Consumers run reads on the blocking pool.
pub trait FileRead: Send + Sync + std::fmt::Debug {
    /// Open a credential stream so each format can enforce its own limits.
    ///
    /// # Errors
    /// The host error if the file cannot be opened.
    fn open_file(&self, path: &str) -> io::Result<Box<dyn Read + '_>>;

    /// Read a complete credential document.
    ///
    /// # Errors
    /// The host error if the file cannot be opened or read.
    fn read_file(&self, path: &str) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.open_file(path)?.read_to_end(&mut bytes)?;
        Ok(bytes)
    }
}

/// `NoFileRead`: the conservative default when the host injected no file
/// capability. Every path reports not found.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoFileRead;

impl FileRead for NoFileRead {
    fn open_file(&self, path: &str) -> io::Result<Box<dyn Read + '_>> {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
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
    fn open_file(&self, path: &str) -> io::Result<Box<dyn Read + '_>> {
        let bytes = self.values.get(path).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("no such file: {path}"))
        })?;
        Ok(Box::new(bytes.as_slice()))
    }
}
