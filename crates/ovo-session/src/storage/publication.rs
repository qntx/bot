//! Directory-bound operations for the export preflight and commit.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use rustix::fs::{AtFlags, Mode, OFlags, mkdirat, openat, renameat, statat, unlinkat};

/// The resolved directory, held from preflight until replacement. The
/// caller's spelling is only used for the final identity check.
pub(super) struct Directory {
    path: PathBuf,
    file: File,
}

impl Directory {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        #[cfg(unix)]
        let file = open_directory(rustix::fs::CWD, path)?;
        #[cfg(windows)]
        let file = open_directory(path)?;
        #[cfg(not(any(unix, windows)))]
        let file = File::open(path)?;
        Ok(Self {
            path: path.to_owned(),
            file,
        })
    }

    fn verify(&self, requested: &Path) -> io::Result<()> {
        #[cfg(unix)]
        let same = super::same_identity(&self.file.metadata()?, &fs::metadata(requested)?);
        #[cfg(windows)]
        let same = same_file::Handle::from_file(self.file.try_clone()?)?
            == same_file::Handle::from_path(requested)?;
        #[cfg(not(any(unix, windows)))]
        let same = super::is_same_file(&self.path, requested)?;
        if !same {
            return Err(io::Error::other("export parent changed during publication"));
        }
        Ok(())
    }

    pub(super) fn publish(
        mut self,
        missing: &Path,
        requested: &Path,
        leaf: &OsStr,
        bytes: &[u8],
    ) -> io::Result<()> {
        for name in missing {
            #[cfg(unix)]
            {
                mkdirat(&self.file, name, Mode::RWXU | Mode::RWXG | Mode::RWXO)?;
                self.file = open_directory(&self.file, Path::new(name))?;
                self.path.push(name);
            }
            #[cfg(not(unix))]
            {
                let child = self.path.join(name);
                fs::create_dir(&child)?;
                self = Self::open(&child)?;
            }
        }
        self.replace(requested, leaf, bytes)
    }

    #[cfg(unix)]
    fn replace(&self, requested: &Path, leaf: &OsStr, bytes: &[u8]) -> io::Result<()> {
        let (name, mut file) = self.temporary(|name| create_file(&self.file, name))?;
        let result = (|| {
            file.write_all(bytes)?;
            file.sync_all()?;
            self.verify(requested)?;
            renameat(&self.file, &name, &self.file, leaf)?;
            Ok(())
        })();
        if result.is_err() {
            unlinkat(&self.file, &name, AtFlags::empty())?;
        }
        result
    }

    #[cfg(not(unix))]
    fn replace(&self, requested: &Path, leaf: &OsStr, bytes: &[u8]) -> io::Result<()> {
        #[cfg(windows)]
        let mut temporary =
            tempfile::Builder::new().make_in(&self.path, clack_private_fs::create_new_file)?;
        #[cfg(not(windows))]
        let mut temporary = tempfile::NamedTempFile::new_in(&self.path)?;
        temporary.write_all(bytes)?;
        temporary.as_file().sync_all()?;
        self.verify(requested)?;
        temporary
            .persist(self.path.join(leaf))
            .map(drop)
            .map_err(|error| error.error)
    }

    // tempfile supplies random names and exclusive-create retries. Cleanup
    // must use unlinkat on the held directory, never the original pathname.
    #[cfg(unix)]
    fn temporary<T>(
        &self,
        create: impl Fn(&OsStr) -> io::Result<T>,
    ) -> io::Result<(std::ffi::OsString, T)> {
        let temp = tempfile::Builder::new()
            .disable_cleanup(true)
            .make_in(&self.path, |path| {
                let name = path.file_name().ok_or(io::ErrorKind::InvalidInput)?;
                Ok((name.to_owned(), create(name)?))
            })?;
        Ok(temp.into_parts().0)
    }
}

#[cfg(unix)]
fn open_directory(parent: impl std::os::fd::AsFd, path: &Path) -> io::Result<File> {
    // Publishing in a write/search-only directory does not require listing it.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let access = OFlags::PATH;
    #[cfg(target_os = "macos")]
    let access = OFlags::from_bits_retain(libc::O_SEARCH.cast_unsigned());
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    let access = OFlags::RDONLY;
    Ok(openat(
        parent,
        path,
        access | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?
    .into())
}

#[cfg(windows)]
fn open_directory(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    // The input is already resolved. Deny delete sharing to keep this
    // directory in place while the ACL adapter and persist use its path.
    let file = fs::OpenOptions::new()
        .access_mode(FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_dir() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    Ok(file)
}

#[cfg(unix)]
fn create_file(dir: &File, name: &OsStr) -> io::Result<File> {
    Ok(openat(
        dir,
        name,
        OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )?
    .into())
}

#[cfg(unix)]
pub(super) fn names_alias(parent: &Path, left: &OsStr, right: &OsStr) -> io::Result<bool> {
    use rustix::io::Errno;

    let parent = Directory::open(parent)?;
    let (name, ()) = parent.temporary(|name| Ok(mkdirat(&parent.file, name, Mode::RWXU)?))?;
    let result = (|| {
        let probe = open_directory(&parent.file, Path::new(&name))?;
        create_file(&probe, left)?;
        let lookup = statat(&probe, right, AtFlags::SYMLINK_NOFOLLOW);
        unlinkat(&probe, left, AtFlags::empty())?;
        match lookup {
            Ok(_) => Ok(true),
            Err(Errno::NOENT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    })();
    unlinkat(&parent.file, &name, AtFlags::REMOVEDIR)?;
    result
}

#[cfg(not(unix))]
pub(super) fn names_alias(parent: &Path, left: &OsStr, right: &OsStr) -> io::Result<bool> {
    let probe = tempfile::tempdir_in(parent)?;
    File::create_new(probe.path().join(left))?;
    let equal = probe.path().join(right).try_exists()?;
    probe.close()?;
    Ok(equal)
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn export_rejects_a_switched_parent_before_commit() {
        let temp = tempfile::tempdir().unwrap();
        let original = temp.path().join("original");
        let switched = temp.path().join("switched");
        let current = temp.path().join("current");
        for parent in [&original, &switched] {
            fs::create_dir(parent).unwrap();
            fs::write(parent.join("history"), b"previous").unwrap();
        }
        symlink(&original, &current).unwrap();
        let directory = Directory::open(&current.canonicalize().unwrap()).unwrap();
        fs::remove_file(&current).unwrap();
        symlink(&switched, &current).unwrap();
        directory
            .publish(Path::new(""), &current, OsStr::new("history"), b"new")
            .unwrap_err();
        for parent in [&original, &switched] {
            assert_eq!(fs::read(parent.join("history")).unwrap(), b"previous");
            assert_eq!(fs::read_dir(parent).unwrap().count(), 1);
        }
    }
}
