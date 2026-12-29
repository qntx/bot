//! A single private reservation per provider, beside the canonical lock.
//! An interrupted exchange must not change pi's credential document.

use std::fs;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

use secrecy::ExposeSecret as _;
use sha2::{Digest as _, Sha256};

use super::{AuthStore, AuthStoreError, Credential, FileLock};
use crate::storage::{Create, check_writable, publish_atomic};

fn marker(lock: &FileLock, provider: &str) -> PathBuf {
    let key = Sha256::digest(provider.as_bytes());
    lock.path().with_extension(format!("oauth-{key:x}.pending"))
}

fn marker_size(path: &Path) -> io::Result<Option<u64>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if !metadata.is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(Some(metadata.len()))
}

fn read_marker(path: &Path) -> io::Result<Option<[u8; 64]>> {
    let Some(size) = marker_size(path)? else {
        return Ok(None);
    };
    if size != 64 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut digest = [0; 64];
    fs::File::open(path)?.read_exact(&mut digest)?;
    if !digest.iter().all(u8::is_ascii_hexdigit) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(Some(digest))
}

impl AuthStore {
    pub(super) fn reserve(
        &self,
        lock: &FileLock,
        provider: &str,
        current: Option<&Credential>,
    ) -> Result<(), AuthStoreError> {
        let Some(Credential::OAuth(credential)) = current else {
            return Err(AuthStoreError::InvalidCredential {
                provider: provider.to_owned(),
            });
        };
        let path = marker(lock, provider);
        let digest = format!(
            "{:x}",
            Sha256::digest(credential.refresh.expose_secret().as_bytes())
        );
        // A different fingerprint means a new login or a committed rotation
        // whose writer stopped before removing the old reservation.
        if let Some(previous) = read_marker(&path).map_err(|error| self.io(error))?
            && previous.eq_ignore_ascii_case(digest.as_bytes())
        {
            return Err(AuthStoreError::Rejected(
                ovo_ai::auth::AuthError::RefreshPending,
            ));
        }
        check_writable(&self.path).map_err(|error| self.io(error))?;
        self.verify(lock)?;
        let published =
            publish_atomic(&path, &digest, Create::OwnerOnly).map_err(|error| self.io(error))?;
        if let Err(error) = published.directory_sync {
            self.release_unsent(lock, provider)?;
            return Err(self.io(error));
        }
        self.verify(lock)
    }

    pub(super) fn release_unsent(
        &self,
        lock: &FileLock,
        provider: &str,
    ) -> Result<(), AuthStoreError> {
        self.verify(lock)?;
        fs::remove_file(marker(lock, provider)).map_err(|source| self.io(source))
    }

    /// Reject a directory, symlink or special file before the credential
    /// rename. Logout can still clear a truncated regular marker.
    pub(super) fn pending_cleanup(
        &self,
        lock: &FileLock,
        provider: &str,
    ) -> Result<Option<PathBuf>, AuthStoreError> {
        let path = marker(lock, provider);
        Ok(marker_size(&path)
            .map_err(|error| self.io(error))?
            .map(|_| path))
    }
}
