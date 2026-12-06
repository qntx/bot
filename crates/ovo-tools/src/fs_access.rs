//! Real `access(2)` checks used by the tools.

use std::io;
use std::path::PathBuf;

/// Check read access with `access(2)` on Unix. The non-Unix fallback uses
/// metadata writability and is not verified against Windows ACL semantics.
#[cfg(not(unix))]
pub(crate) async fn access_read(path: &str) -> io::Result<()> {
    let metadata = tokio::fs::metadata(path).await?;
    if metadata.permissions().readonly() {
        return Err(io::Error::from_raw_os_error(13));
    }
    Ok(())
}

/// Check read and write access with `access(2)` on Unix. The non-Unix
/// fallback uses metadata writability and is not verified against Windows ACL
/// semantics.
#[cfg(not(unix))]
pub(crate) async fn access_read_write(path: &str) -> io::Result<()> {
    access_read(path).await
}

#[cfg(unix)]
async fn access(path: &str, write: bool) -> io::Result<()> {
    let path = PathBuf::from(path);
    tokio::task::spawn_blocking(move || {
        let access = if write {
            rustix::fs::Access::READ_OK.union(rustix::fs::Access::WRITE_OK)
        } else {
            rustix::fs::Access::READ_OK
        };
        rustix::fs::access(path, access).map_err(io::Error::from)
    })
    .await
    .unwrap_or_else(|error| Err(io::Error::other(error)))
}

/// Check read access with `access(2)`.
#[cfg(unix)]
pub(crate) async fn access_read(path: &str) -> io::Result<()> {
    access(path, false).await
}

/// Check read and write access with `access(2)`.
#[cfg(unix)]
pub(crate) async fn access_read_write(path: &str) -> io::Result<()> {
    access(path, true).await
}

/// Check existence with `access(F_OK)` on Unix; the non-Unix fallback uses
/// `try_exists` and is unverified for Windows Store aliases.
pub(crate) async fn access_exists(path: &str) -> io::Result<()> {
    #[cfg(unix)]
    {
        let path = PathBuf::from(path);
        tokio::task::spawn_blocking(move || {
            rustix::fs::access(path, rustix::fs::Access::EXISTS).map_err(io::Error::from)
        })
        .await
        .unwrap_or_else(|error| Err(io::Error::other(error)))
    }
    #[cfg(not(unix))]
    {
        return if tokio::fs::metadata(path).await.is_ok() {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(2))
        };
    }
}
