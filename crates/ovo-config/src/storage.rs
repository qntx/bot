//! Blocking filesystem primitives shared by the configuration stores.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn read_text(path: &Path) -> io::Result<Option<String>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let text = String::from_utf8_lossy(&bytes);
    Ok(Some(
        text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned(),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) enum Create {
    Private,
    Default,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) enum DirMode {
    Private,
    Default,
}

#[cfg(unix)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn set_dir_mode(path: &Path, mode: DirMode) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    if mode == DirMode::Private {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

#[cfg(not(unix))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn set_dir_mode(_path: &Path, _mode: DirMode) -> io::Result<()> {
    Ok(())
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) fn ensure_dir(path: &Path, mode: DirMode) -> io::Result<()> {
    if path.is_dir() {
        return Ok(());
    }
    if path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "directory path exists and is not a directory",
        ));
    }
    let mut missing = Vec::new();
    let mut cursor = path;
    while !cursor.exists() {
        missing.push(cursor);
        let Some(parent) = cursor.parent() else {
            break;
        };
        cursor = parent;
    }
    for dir in missing.into_iter().rev() {
        match fs::create_dir(dir) {
            Ok(()) => set_dir_mode(dir, mode)?,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists && dir.is_dir() => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn write_target(path: &Path) -> PathBuf {
    if let Ok(real) = fs::canonicalize(path) {
        return real;
    }
    let Some(parent) = path.parent() else {
        return path.to_path_buf();
    };
    let Some(name) = path.file_name() else {
        return path.to_path_buf();
    };
    fs::canonicalize(parent)
        .unwrap_or_else(|_| parent.to_path_buf())
        .join(name)
}

#[cfg(unix)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn existing_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;

    fs::metadata(path)
        .ok()
        .map(|m| m.permissions().mode() & 0o777)
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn temp_path(target: &Path) -> PathBuf {
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    target.with_file_name(format!(".{name}.{counter}.{nanos}.tmp"))
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn cleanup<T>(temp: &Path, result: io::Result<T>) -> io::Result<T> {
    if result.is_err() {
        drop(fs::remove_file(temp));
    }
    result
}

#[cfg(unix)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn sync_dir(path: &Path) -> io::Result<()> {
    let dir = File::open(path)?;
    rustix::fs::fsync(&dir).map_err(io::Error::from)
}

#[cfg(not(unix))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn sync_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Replace a file atomically. Hard links to the old inode keep the old
/// contents, unlike upstream's in-place write.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) fn write_atomic(path: &Path, text: &str, create: Create) -> io::Result<()> {
    let target = write_target(path);
    let Some(parent) = target.parent() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "file path has no parent directory",
        ));
    };
    ensure_dir(
        parent,
        if create == Create::Private {
            DirMode::Private
        } else {
            DirMode::Default
        },
    )?;

    let exists = fs::metadata(&target).is_ok();
    if exists {
        OpenOptions::new().write(true).open(&target)?;
    }

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        let mode = existing_mode(&target).or(match create {
            Create::Private => Some(0o600),
            Create::Default => None,
        });
        if let Some(mode) = mode {
            options.mode(mode);
        }
    }

    let mut collision = None;
    for _ in 0..100 {
        let temp = temp_path(&target);
        let file = match options.open(&temp) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                collision = Some(error);
                continue;
            }
            Err(error) => return Err(error),
        };
        let result = (|| {
            let mut file = file;
            file.write_all(text.as_bytes())?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp, &target)?;
            sync_dir(parent)?;
            Ok(())
        })();
        return cleanup(&temp, result);
    }
    Err(collision.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::AlreadyExists, "temporary file collision")
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) enum RetryPolicy {
    Fixed { attempts: u32, delay: Duration },
    Backoff { deadline: Duration },
}

#[derive(Clone, Debug)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) struct LockOptions {
    pub(crate) lock_path: Option<PathBuf>,
    pub(crate) realpath: bool,
    pub(crate) stale: Duration,
    pub(crate) retry: RetryPolicy,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) const fn settings_lock_options() -> LockOptions {
    LockOptions {
        lock_path: None,
        realpath: false,
        stale: Duration::from_secs(10),
        retry: RetryPolicy::Fixed {
            attempts: 10,
            delay: Duration::from_millis(20),
        },
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) fn trust_lock_options(file: &Path) -> LockOptions {
    let mut lock = file.as_os_str().to_os_string();
    lock.push(".lock");
    LockOptions {
        lock_path: Some(PathBuf::from(lock)),
        realpath: false,
        stale: Duration::from_secs(10),
        retry: RetryPolicy::Fixed {
            attempts: 10,
            delay: Duration::from_millis(20),
        },
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) const fn auth_lock_options() -> LockOptions {
    LockOptions {
        lock_path: None,
        realpath: true,
        stale: Duration::from_secs(30),
        retry: RetryPolicy::Backoff {
            deadline: Duration::from_secs(30),
        },
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) enum LockError {
    #[error("lock file is already being held: {}", lock.display())]
    Held { lock: PathBuf },
    #[error("failed to acquire lock {}: {source}", lock.display())]
    Io {
        lock: PathBuf,
        #[source]
        source: io::Error,
    },
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
enum Acquire {
    Acquired,
    Held,
    RetryNow,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
fn acquire_once(lock: &Path, stale: Duration) -> io::Result<Acquire> {
    match fs::create_dir(lock) {
        Ok(()) => return Ok(Acquire::Acquired),
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
        Err(_) => {}
    }
    let metadata = match fs::metadata(lock) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Acquire::RetryNow),
        Err(error) => return Err(error),
    };
    let mtime = metadata.modified()?;
    let cutoff = SystemTime::now()
        .checked_sub(stale)
        .unwrap_or(SystemTime::UNIX_EPOCH);
    if mtime >= cutoff {
        return Ok(Acquire::Held);
    }
    match fs::remove_dir(lock) {
        Ok(()) => Ok(Acquire::RetryNow),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Acquire::RetryNow),
        Err(error) => Err(error),
    }
}

#[derive(Debug)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
pub(crate) struct FileLock {
    lock: PathBuf,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by later configuration store modules")
)]
impl FileLock {
    #[expect(
        clippy::disallowed_methods,
        clippy::excessive_nesting,
        reason = "a synchronous proper-lockfile acquisition retries by sleeping briefly off the critical section"
    )]
    pub(crate) fn acquire(file: &Path, options: &LockOptions) -> Result<Self, LockError> {
        let realpath = if options.realpath {
            Some(fs::canonicalize(file))
        } else {
            None
        };
        let base = match realpath {
            Some(Ok(real)) => real,
            Some(Err(source)) => {
                let mut name = file.as_os_str().to_os_string();
                name.push(".lock");
                return Err(LockError::Io {
                    lock: PathBuf::from(name),
                    source,
                });
            }
            None => file.to_path_buf(),
        };
        let lock = options.lock_path.clone().unwrap_or_else(|| {
            let mut name = base.as_os_str().to_os_string();
            name.push(".lock");
            PathBuf::from(name)
        });
        let stale = options.stale.max(Duration::from_millis(2000));
        let started = Instant::now();
        let mut attempts = 0_u32;
        let mut backoff = Duration::from_millis(10);
        loop {
            attempts += 1;
            let outcome = acquire_once(&lock, stale).map_err(|source| LockError::Io {
                lock: lock.clone(),
                source,
            })?;
            match outcome {
                Acquire::Acquired => return Ok(Self { lock }),
                Acquire::RetryNow => continue,
                Acquire::Held => {}
            }
            match options.retry {
                RetryPolicy::Fixed {
                    attempts: max,
                    delay,
                } => {
                    if attempts >= max {
                        return Err(LockError::Held { lock });
                    }
                    thread::sleep(delay);
                }
                RetryPolicy::Backoff { deadline } => {
                    if started.elapsed() >= deadline {
                        return Err(LockError::Held { lock });
                    }
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(1));
                }
            }
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.lock
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        drop(fs::remove_dir(&self.lock));
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn read_text_strips_bom_and_decodes_lossily() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("x.json");
        fs::write(&path, b"\xef\xbb\xbf{\"x\":\xff}").unwrap();
        assert_eq!(read_text(&path).unwrap().unwrap(), "{\"x\":�}");
        assert_eq!(read_text(&temp.path().join("missing")).unwrap(), None);
    }

    #[test]
    fn write_atomic_creates_private_file_and_parent() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("a/b/settings.json");
        write_atomic(&path, "{}", Create::Private).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "{}");
        assert_eq!(mode(&path), 0o600);
        assert_eq!(mode(path.parent().unwrap()), 0o700);
    }

    #[test]
    fn write_atomic_default_uses_process_default_and_preserves_existing_mode() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("x.json");
        write_atomic(&path, "one", Create::Default).unwrap();
        assert_ne!(mode(&path), 0o600);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        write_atomic(&path, "two", Create::Private).unwrap();
        assert_eq!(mode(&path), 0o640);
        assert_eq!(fs::read_to_string(&path).unwrap(), "two");
    }

    #[test]
    fn write_atomic_refuses_read_only_file_without_changing_it() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("x.json");
        fs::write(&path, "old").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
        let error = write_atomic(&path, "new", Create::Private).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read_to_string(&path).unwrap(), "old");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_writes_through_a_symlink() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target.json");
        let link = temp.path().join("link.json");
        fs::write(&target, "old").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        write_atomic(&link, "new", Create::Private).unwrap();
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), "new");
    }

    #[test]
    fn write_atomic_leaves_no_temp_files_after_success_or_failure() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("x.json");
        write_atomic(&path, "ok", Create::Private).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
        let _ = write_atomic(&path, "no", Create::Private).unwrap_err();
        let entries = fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        assert_eq!(entries, vec![std::ffi::OsString::from("x.json")]);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    fn lock_path(file: &Path) -> PathBuf {
        let mut name = file.as_os_str().to_os_string();
        name.push(".lock");
        PathBuf::from(name)
    }

    #[test]
    fn file_lock_acquires_and_releases() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("settings.json");
        fs::write(&file, "{}").unwrap();
        let lock = FileLock::acquire(&file, &settings_lock_options()).unwrap();
        assert!(lock.path().is_dir());
        drop(lock);
        assert!(!lock_path(&file).exists());
    }

    #[test]
    fn held_lock_retries_the_fixed_policy() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("settings.json");
        fs::write(&file, "{}").unwrap();
        fs::create_dir(lock_path(&file)).unwrap();
        let started = Instant::now();
        let error = FileLock::acquire(&file, &settings_lock_options()).unwrap_err();
        assert!(matches!(error, LockError::Held { .. }));
        assert!(started.elapsed() >= Duration::from_millis(180));
        fs::remove_dir(lock_path(&file)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn stale_lock_is_taken_over() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("settings.json");
        fs::write(&file, "{}").unwrap();
        let lock_path = lock_path(&file);
        fs::create_dir(&lock_path).unwrap();
        let times = rustix::fs::Timestamps {
            last_access: rustix::fs::Timespec {
                tv_sec: 1,
                tv_nsec: 0,
            },
            last_modification: rustix::fs::Timespec {
                tv_sec: 1,
                tv_nsec: 0,
            },
        };
        rustix::fs::utimensat(
            rustix::fs::CWD,
            &lock_path,
            &times,
            rustix::fs::AtFlags::empty(),
        )
        .unwrap();
        let lock = FileLock::acquire(&file, &settings_lock_options()).unwrap();
        drop(lock);
    }

    #[test]
    fn trust_lock_uses_the_explicit_lock_path() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("trust.json");
        fs::write(&file, "{}").unwrap();
        let lock = FileLock::acquire(&file, &trust_lock_options(&file)).unwrap();
        assert_eq!(lock.path(), &lock_path(&file));
    }

    #[cfg(unix)]
    #[test]
    fn realpath_lock_follows_the_file_symlink() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target.json");
        let link = temp.path().join("link.json");
        fs::write(&target, "{}").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let lock = FileLock::acquire(&link, &auth_lock_options()).unwrap();
        assert_eq!(lock.path(), &lock_path(&fs::canonicalize(&target).unwrap()));
    }
}
