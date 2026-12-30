//! Tool access checks use `access(2)` on Unix and file metadata elsewhere.

use std::io;
#[cfg(unix)]
use std::path::PathBuf;

#[cfg(not(unix))]
pub(crate) use non_unix::{access_exists, access_read, access_read_write};

#[cfg(any(not(unix), test))]
mod non_unix {
    use super::io;

    // The read-only attribute restricts writes, not reads. The actual open
    // enforces ACLs that metadata alone cannot check.
    pub(crate) use access_exists as access_read;

    pub(crate) async fn access_exists(path: &str) -> io::Result<()> {
        tokio::fs::metadata(path).await.map(|_| ())
    }

    pub(crate) async fn access_read_write(path: &str) -> io::Result<()> {
        if tokio::fs::metadata(path).await?.permissions().readonly() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(())
    }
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

/// Check existence with `access(F_OK)`.
#[cfg(unix)]
pub(crate) async fn access_exists(path: &str) -> io::Result<()> {
    let path = PathBuf::from(path);
    tokio::task::spawn_blocking(move || {
        rustix::fs::access(path, rustix::fs::Access::EXISTS).map_err(io::Error::from)
    })
    .await
    .unwrap_or_else(|error| Err(io::Error::other(error)))
}

#[cfg(test)]
mod tests {
    use super::{io, non_unix};

    #[tokio::test]
    async fn non_unix_readonly_allows_read_and_denies_write() {
        let file = tempfile::NamedTempFile::new().expect("temp file");
        let path = file.path().to_str().expect("UTF-8 path").to_owned();
        non_unix::access_read_write(&path).await.expect("writable");
        let handle = file.as_file();
        let original = handle.metadata().expect("metadata").permissions();
        let mut readonly = original.clone();
        readonly.set_readonly(true);
        handle.set_permissions(readonly).expect("make read-only");
        let read = non_unix::access_read(&path).await;
        let write = non_unix::access_read_write(&path).await;
        handle
            .set_permissions(original)
            .expect("restore permissions");
        read.expect("read-only files are readable");
        let denied = write.expect_err("read-only file");
        assert_eq!(denied.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(crate::node_error::errno_name(&denied), "EACCES");
        file.close().expect("delete file");
        let missing = non_unix::access_exists(&path)
            .await
            .expect_err("deleted file");
        assert_eq!(missing.kind(), io::ErrorKind::NotFound);
        let invalid = non_unix::access_exists("\0")
            .await
            .expect_err("invalid path");
        assert_eq!(invalid.kind(), io::ErrorKind::InvalidInput);
    }
}
