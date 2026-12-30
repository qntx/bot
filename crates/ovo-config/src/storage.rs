//! Blocking filesystem primitives shared by the configuration stores.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn read_text(path: &Path) -> io::Result<Option<String>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let text = String::from_utf8_lossy(&bytes);
    Ok(Some(text.trim_prefix('\u{feff}').to_owned()))
}

/// Read a text file that will be rewritten: invalid UTF-8 is an error
/// because lossy decoding would silently replace the bytes on write.
pub(crate) fn read_text_strict(path: &Path) -> io::Result<Option<String>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    Ok(Some(text.trim_prefix('\u{feff}').to_owned()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Create {
    /// Restrict replacements as well as new files to the owner.
    OwnerOnly,
    Private,
    Default,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirMode {
    Private,
    Default,
}

impl Create {
    const fn dir_mode(self) -> DirMode {
        match self {
            Self::Default => DirMode::Default,
            Self::Private | Self::OwnerOnly => DirMode::Private,
        }
    }
}

#[cfg(unix)]
fn set_dir_mode(path: &Path, mode: DirMode) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    if mode == DirMode::Private {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn set_dir_mode(_path: &Path, _mode: DirMode) -> io::Result<()> {
    Ok(())
}

pub(crate) fn ensure_dir(path: &Path, mode: DirMode) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    // One stat decides: separate is_dir/exists probes disagree when a
    // concurrent creator makes the directory between them.
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => return Ok(()),
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "directory path exists and is not a directory",
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let mut missing = Vec::new();
    let mut cursor = path;
    while !cursor.as_os_str().is_empty() && !cursor.exists() {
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

fn write_target(path: &Path) -> PathBuf {
    if let Ok(real) = fs::canonicalize(path) {
        return real;
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let Some(name) = path.file_name() else {
        return path.to_path_buf();
    };
    fs::canonicalize(parent)
        .unwrap_or_else(|_| parent.to_path_buf())
        .join(name)
}

#[cfg(unix)]
fn existing_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;

    fs::metadata(path)
        .ok()
        .map(|m| m.permissions().mode() & 0o777)
}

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

fn cleanup<T>(temp: &Path, result: io::Result<T>) -> io::Result<T> {
    if result.is_err() {
        drop(fs::remove_file(temp));
    }
    result
}

#[cfg(unix)]
fn sync_dir(path: &Path) -> io::Result<()> {
    let dir = File::open(path)?;
    rustix::fs::fsync(&dir).map_err(io::Error::from)
}

#[cfg(not(unix))]
fn sync_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

pub(crate) fn check_writable(path: &Path) -> io::Result<()> {
    OpenOptions::new().write(true).open(path)?;
    Ok(())
}

/// Replace a file atomically. Hard links to the old inode keep the old
/// contents, unlike upstream's in-place write.
pub(crate) fn write_atomic(path: &Path, text: &str, create: Create) -> io::Result<()> {
    let target = write_target(path);
    let Some(parent) = target.parent() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "file path has no parent directory",
        ));
    };
    ensure_dir(parent, create.dir_mode())?;

    if target.try_exists()? {
        check_writable(&target)?;
    }

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    let mode = match create {
        Create::OwnerOnly => Some(existing_mode(&target).unwrap_or(0o600) & 0o600),
        Create::Private => existing_mode(&target).or(Some(0o600)),
        Create::Default => existing_mode(&target),
    };
    #[cfg(unix)]
    if let Some(mode) = mode {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(mode);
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
            #[cfg(unix)]
            if let Some(mode) = mode {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(fs::Permissions::from_mode(mode))?;
            }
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

/// Create `path` with `text` only when it does not exist. `create_new` is
/// the atomic no-overwrite operation; a racing creator never replaces the
/// first file.
pub(crate) fn create_file_if_missing(path: &Path, text: &str, create: Create) -> io::Result<()> {
    let target = write_target(path);
    let Some(parent) = target.parent() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "file path has no parent directory",
        ));
    };
    ensure_dir(parent, create.dir_mode())?;

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if create != Create::Default {
        use std::os::unix::fs::OpenOptionsExt;

        options.mode(0o600);
    }
    let mut file = match options.open(&target) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Ok(()),
        Err(error) => return Err(error),
    };
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    sync_dir(parent)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetryPolicy {
    Fixed { attempts: u32, delay: Duration },
    Backoff { deadline: Duration },
}

#[derive(Clone, Debug)]
pub(crate) struct LockOptions {
    pub(crate) lock_path: Option<PathBuf>,
    pub(crate) realpath: bool,
    pub(crate) stale: Duration,
    pub(crate) retry: RetryPolicy,
}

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

/// A lock-directory failure shared by the configuration stores.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LockError {
    /// The lock directory is already held by another writer.
    #[error("lock file is already being held: {}", lock.display())]
    Held {
        /// The lock directory.
        lock: PathBuf,
    },
    /// Lock acquisition was cancelled.
    #[error("lock acquisition was cancelled")]
    Cancelled,
    /// The lock directory was removed or replaced while this writer held it.
    #[error("lock was lost: {}", lock.display())]
    Lost {
        /// The lock directory.
        lock: PathBuf,
    },
    /// Lock-directory I/O failed.
    #[error("failed to acquire lock {}: {source}", lock.display())]
    Io {
        /// The lock directory.
        lock: PathBuf,
        /// The I/O error.
        #[source]
        source: io::Error,
    },
}

enum Acquire {
    Acquired(LockState),
    Held,
    RetryNow,
}

#[cfg(test)]
fn lock_mtime(lock: &Path) -> io::Result<SystemTime> {
    fs::metadata(lock)?.modified()
}

#[cfg(test)]
pub(crate) fn lock_path(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(".lock");
    PathBuf::from(name)
}

#[cfg(all(test, unix))]
pub(crate) fn set_epoch_time(path: &Path) -> io::Result<()> {
    let times = rustix::fs::Timestamps {
        last_access: rustix::fs::Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
        last_modification: rustix::fs::Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
    };
    rustix::fs::utimensat(rustix::fs::CWD, path, &times, rustix::fs::AtFlags::empty())
        .map_err(io::Error::from)
}

fn acquire_once(lock: &Path, stale: Duration) -> io::Result<Acquire> {
    match fs::create_dir(lock) {
        Ok(()) => {
            return match LockState::open(lock) {
                Ok(state) => Ok(Acquire::Acquired(state)),
                Err(error) => {
                    drop(fs::remove_dir(lock));
                    Err(error)
                }
            };
        }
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

/// The bookkeeping the guard, its refresh thread, and `verify`
/// share. Every directory stat and timestamp bump happens with the
/// mutex held, so a verify never compares against a half-updated
/// mtime.
#[derive(Debug)]
struct LockState {
    directory: same_file::Handle,
    /// The directory mtime this owner last wrote or observed.
    mtime: SystemTime,
    /// The refresh thread saw the directory removed or replaced, or
    /// the ownership record can no longer be trusted. Either way the
    /// transaction must fail rather than write.
    compromised: bool,
    /// Set by `Drop` to end the refresh thread.
    stop: bool,
}

#[derive(Debug)]
struct LockShared {
    state: std::sync::Mutex<LockState>,
    wake: std::sync::Condvar,
}

impl LockState {
    fn open(path: &Path) -> io::Result<Self> {
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            // FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES, FILE_FLAG_BACKUP_SEMANTICS
            options.access_mode(0x180).custom_flags(0x0200_0000);
        }
        let directory = same_file::Handle::from_file(options.open(path)?)?;
        let mtime = directory.as_file().metadata()?.modified()?;
        Ok(Self {
            directory,
            mtime,
            compromised: false,
            stop: false,
        })
    }

    fn owned_mtime(&self, path: &Path) -> io::Result<Option<SystemTime>> {
        let current = same_file::Handle::from_path(path)?;
        if self.directory != current {
            return Ok(None);
        }
        current.as_file().metadata()?.modified().map(Some)
    }
}

/// One proper-lockfile `updateLock` round: confirm the directory is
/// still the one this owner recorded, then bump its mtime so the
/// stale clock restarts. A takeover — removal or replacement — is a
/// compromise; transient stat failures retry next round.
fn refresh_once(lock: &Path, state: &mut LockState) {
    match state.owned_mtime(lock) {
        Ok(Some(mtime)) if state.mtime == mtime => bump(lock, state),
        Err(error) if error.kind() != io::ErrorKind::NotFound => {}
        _ => state.compromised = true,
    }
}

fn bump(lock: &Path, state: &mut LockState) {
    // A stale takeover between stat and set_modified must neither refresh
    // the successor's directory nor adopt its timestamp as our own.
    if state
        .directory
        .as_file()
        .set_modified(SystemTime::now())
        .is_ok()
    {
        match state.owned_mtime(lock) {
            Ok(Some(bumped)) => state.mtime = bumped,
            _ => state.compromised = true,
        }
    }
}

#[expect(
    clippy::significant_drop_tightening,
    reason = "the mutex must stay held through the refresh stat/utime sequence so a concurrent verify never compares against a half-updated timestamp"
)]
fn refresh_loop(lock: &Path, shared: &LockShared, update: Duration) {
    loop {
        let guard = shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The stop flag must be read before waiting: a notify sent
        // while this thread is not yet waiting is lost, and without
        // the check a released lock would keep the thread — and the
        // joining drop — for a whole refresh interval.
        if guard.stop {
            return;
        }
        let (mut state, timeout) = shared
            .wake
            .wait_timeout(guard, update)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.stop {
            return;
        }
        if timeout.timed_out() {
            refresh_once(lock, &mut state);
        }
        drop(state);
    }
}

#[derive(Debug)]
pub(crate) struct FileLock {
    lock: PathBuf,
    shared: Arc<LockShared>,
    refresh: Option<thread::JoinHandle<()>>,
}

impl FileLock {
    pub(crate) fn acquire(file: &Path, options: &LockOptions) -> Result<Self, LockError> {
        Self::acquire_cancellable(file, options, None)
    }

    #[expect(
        clippy::disallowed_methods,
        clippy::excessive_nesting,
        reason = "a synchronous proper-lockfile acquisition retries by sleeping briefly off the critical section"
    )]
    pub(crate) fn acquire_cancellable(
        file: &Path,
        options: &LockOptions,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<Self, LockError> {
        let is_cancelled = || cancelled.is_some_and(|cancelled| cancelled());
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
            if is_cancelled() {
                return Err(LockError::Cancelled);
            }
            attempts += 1;
            let outcome = acquire_once(&lock, stale).map_err(|source| LockError::Io {
                lock: lock.clone(),
                source,
            })?;
            match outcome {
                Acquire::Acquired(state) => {
                    let shared = Arc::new(LockShared {
                        state: std::sync::Mutex::new(state),
                        wake: std::sync::Condvar::new(),
                    });
                    // proper-lockfile refreshes a held lock at half
                    // the stale horizon so a long transaction keeps
                    // its mutual exclusion; without it the lock
                    // silently expires mid-write.
                    let update = stale / 2;
                    let thread_lock = lock.clone();
                    let thread_shared = Arc::clone(&shared);
                    let refresh = match thread::Builder::new()
                        .name(String::from("ovo-lock-refresh"))
                        .spawn(move || refresh_loop(&thread_lock, &thread_shared, update))
                    {
                        Ok(handle) => handle,
                        Err(source) => {
                            drop(fs::remove_dir(&lock));
                            return Err(LockError::Io { lock, source });
                        }
                    };
                    return Ok(Self {
                        lock,
                        shared,
                        refresh: Some(refresh),
                    });
                }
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
                    if is_cancelled() {
                        return Err(LockError::Cancelled);
                    }
                    thread::sleep(delay);
                }
                RetryPolicy::Backoff { deadline } => {
                    if started.elapsed() >= deadline {
                        return Err(LockError::Held { lock });
                    }
                    if is_cancelled() {
                        return Err(LockError::Cancelled);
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

    /// Verifies that the lock still belongs to this owner: the refresh
    /// thread has not seen a compromise and the directory still has the
    /// mtime this owner last wrote. The stat is compared under the same
    /// mutex the refreshes bump in, so a verify never races a
    /// half-updated timestamp.
    ///
    /// Verification and the atomic rename it guards are separate system calls, so a
    /// takeover exactly between them cannot be excluded. A takeover that completes
    /// while a suspended creator has not yet read the first directory time also
    /// cannot be distinguished.
    pub(crate) fn verify(&self) -> Result<(), LockError> {
        let state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.compromised {
            return Err(LockError::Lost {
                lock: self.lock.clone(),
            });
        }
        match state.owned_mtime(&self.lock) {
            Ok(Some(mtime)) if state.mtime == mtime => Ok(()),
            Ok(_) => Err(LockError::Lost {
                lock: self.lock.clone(),
            }),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Err(LockError::Lost {
                lock: self.lock.clone(),
            }),
            Err(source) => Err(LockError::Io {
                lock: self.lock.clone(),
                source,
            }),
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stop = true;
        self.shared.wake.notify_one();
        if let Some(refresh) = self.refresh.take() {
            drop(refresh.join());
        }
        // A compromised lock belongs to whoever took it over: removing
        // the directory would delete their exclusion, not ours.
        if self.verify().is_ok() {
            drop(fs::remove_dir(&self.lock));
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::indexing_slicing,
    clippy::needless_pass_by_value,
    clippy::shadow_unrelated,
    reason = "lock-interop tests use fixed JSON shapes, process timing, and compact repeated bindings"
)]
mod tests {
    use std::io::{BufRead, BufReader, Read};
    use std::os::unix::fs::PermissionsExt;
    use std::process::{Child, Command, Stdio};

    use serde_json::{Value, json};

    use super::*;
    use crate::settings::{SettingsManager, SettingsWriteError};
    use crate::{AgentDir, AuthStore, TrustStore};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap()
    }

    fn node_available(root: &Path) -> bool {
        root.join("node_modules/@earendil-works/pi-coding-agent/package.json")
            .exists()
            && Command::new("node")
                .arg("--version")
                .output()
                .is_ok_and(|output| output.status.success())
    }

    fn require_node() -> bool {
        let root = repo_root();
        if node_available(&root) {
            return true;
        }
        assert!(
            std::env::var_os("OVO_REQUIRE_NODE").is_none(),
            "node or @earendil-works/pi-coding-agent is missing"
        );
        println!("skipping live lock interop: node or @earendil-works/pi-coding-agent is missing");
        false
    }

    fn driver(command: &str, args: Value) -> (bool, String) {
        let output = Command::new("node")
            .arg("scripts/parity/config-driver.ts")
            .arg(command)
            .arg(args.to_string())
            .current_dir(repo_root())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        (output.status.success(), format!("{stdout}{stderr}"))
    }

    fn driver_json(command: &str, args: Value) -> Value {
        let (ok, text) = driver(command, args);
        assert!(ok, "{command}: {text}");
        let line = text.lines().next().unwrap_or_default();
        serde_json::from_str(line).unwrap()
    }

    fn hold_lock(path: &Path, realpath: bool, lockfile_path: Option<&Path>, ms: u64) -> Child {
        let mut args = json!({"path": path, "realpath": realpath, "ms": ms, "stale": 30000});
        if let Some(lockfile_path) = lockfile_path {
            args["lockfilePath"] = json!(lockfile_path);
        }
        let mut child = Command::new("node")
            .arg("scripts/parity/config-driver.ts")
            .arg("hold-lock")
            .arg(args.to_string())
            .current_dir(repo_root())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "locked\n");
        thread::spawn(move || {
            let mut rest = Vec::new();
            drop(reader.read_to_end(&mut rest));
        });
        child
    }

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
    fn ensure_dir_creates_accepts_dirs_and_refuses_files() {
        let temp = tempfile::tempdir().unwrap();
        let nested = temp.path().join("a/b/c");
        ensure_dir(&nested, DirMode::Default).unwrap();
        assert!(nested.is_dir());
        ensure_dir(&nested, DirMode::Default).unwrap();

        let file = temp.path().join("file");
        fs::write(&file, "x").unwrap();
        let error = ensure_dir(&file, DirMode::Default).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(
            error.to_string(),
            "directory path exists and is not a directory"
        );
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
        set_epoch_time(&lock_path).unwrap();
        let lock = FileLock::acquire(&file, &settings_lock_options()).unwrap();
        drop(lock);
    }

    #[cfg(unix)]
    #[test]
    fn heartbeat_cannot_adopt_a_takeover_between_stat_and_bump() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("auth.json");
        fs::write(&file, "{}").unwrap();
        let old = FileLock::acquire(&file, &auth_lock_options()).unwrap();
        let dir = old.path();
        let mut state = old.shared.state.lock().unwrap();
        assert_eq!(lock_mtime(dir).unwrap(), state.mtime);
        set_epoch_time(dir).unwrap();
        let new = FileLock::acquire(&file, &auth_lock_options()).unwrap();
        write_atomic(&file, "new login", Create::OwnerOnly).unwrap();
        let before = lock_mtime(dir).unwrap();
        bump(dir, &mut state);
        drop(state);
        assert!(matches!(old.verify(), Err(LockError::Lost { .. })));
        drop(old);
        new.verify().unwrap();
        assert_eq!(lock_mtime(new.path()).unwrap(), before);
    }

    fn short_stale_options() -> LockOptions {
        LockOptions {
            lock_path: None,
            realpath: false,
            stale: Duration::from_secs(2),
            retry: RetryPolicy::Fixed {
                attempts: 1,
                delay: Duration::from_millis(5),
            },
        }
    }

    /// A replaced lock directory belongs to the takeover: the refresh
    /// thread must neither freshen it nor treat it as ours, and the
    /// held transaction must read as lost.
    #[test]
    fn refresh_thread_never_freshens_a_takeovers_lock_dir() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("auth.json");
        fs::write(&file, "{}").unwrap();
        let options = short_stale_options();
        let lock = FileLock::acquire(&file, &options).unwrap();
        let dir = lock_path(&file);
        thread::sleep(Duration::from_millis(300));
        fs::remove_dir(&dir).unwrap();
        fs::create_dir(&dir).unwrap();
        let foreign = lock_mtime(&dir).unwrap();
        // Two full refresh rounds at stale/2 = 1s: the mtime of a
        // foreign directory must stay exactly as the takeover left it.
        thread::sleep(Duration::from_millis(2400));
        assert_eq!(
            lock_mtime(&dir).unwrap(),
            foreign,
            "the refresh thread must not freshen a lock it lost"
        );
        assert!(matches!(lock.verify(), Err(LockError::Lost { .. })));
    }

    /// A released lock ends its refresh thread immediately: the
    /// thread can only miss the condvar notify when it has not begun
    /// waiting, and the pre-wait stop read is what bounds the join.
    /// Without it, rapid store operations stall a whole refresh
    /// interval each — five seconds for the settings lock.
    #[test]
    fn releasing_a_lock_ends_the_refresh_thread_promptly() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("bench.json");
        fs::write(&file, "{}").unwrap();
        let options = settings_lock_options();
        let started = Instant::now();
        for _ in 0..30 {
            let lock = FileLock::acquire(&file, &options).unwrap();
            drop(lock);
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(3),
            "30 acquire/release cycles must not wait on refresh intervals: {elapsed:?}"
        );
    }

    /// proper-lockfile keeps a held lock fresh: a transaction that runs
    /// past the stale horizon — a slow OAuth exchange is the real one —
    /// must still exclude every other acquirer. Without the refresh,
    /// two credential transactions overlap and the single-use rotation
    /// grant is submitted twice.
    #[test]
    fn held_lock_stays_exclusive_past_its_stale_horizon() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("auth.json");
        fs::write(&file, "{}").unwrap();
        let options = short_stale_options();
        let lock = FileLock::acquire(&file, &options).unwrap();
        thread::sleep(Duration::from_secs(3));
        let error = FileLock::acquire(&file, &options).unwrap_err();
        assert!(
            matches!(error, LockError::Held { .. }),
            "a live lock past its stale horizon must still report Held"
        );
        lock.verify().unwrap();
        drop(lock);
        assert!(FileLock::acquire(&file, &options).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn replaced_lock_is_lost_and_left_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("settings.json");
        fs::write(&file, "{}").unwrap();
        let lock = FileLock::acquire(&file, &settings_lock_options()).unwrap();
        let lock_path = lock_path(&file);
        fs::remove_dir(&lock_path).unwrap();
        fs::create_dir(&lock_path).unwrap();
        set_epoch_time(&lock_path).unwrap();

        let error = lock.verify().unwrap_err();
        assert!(
            matches!(&error, LockError::Lost { lock: lost } if lost == &lock_path),
            "expected lost lock at {}, got {error:?}",
            lock_path.display()
        );
        drop(lock);
        assert!(lock_path.is_dir());
        fs::remove_dir(lock_path).unwrap();
    }

    #[test]
    fn removed_lock_is_lost() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("settings.json");
        fs::write(&file, "{}").unwrap();
        let lock = FileLock::acquire(&file, &settings_lock_options()).unwrap();
        let lock_path = lock_path(&file);
        fs::remove_dir(&lock_path).unwrap();

        let error = lock.verify().unwrap_err();
        assert!(
            matches!(&error, LockError::Lost { lock: lost } if lost == &lock_path),
            "expected lost lock at {}, got {error:?}",
            lock_path.display()
        );
        drop(lock);
        assert!(!lock_path.exists());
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
    #[test]
    fn pi_writes_fail_while_ovo_holds_settings_and_trust_locks() {
        if !require_node() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let agent_path = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(&agent_path).unwrap();
        fs::create_dir_all(&cwd).unwrap();
        let settings_path = agent_path.join("settings.json");
        fs::write(&settings_path, "{}").unwrap();
        let settings_lock = FileLock::acquire(&settings_path, &settings_lock_options()).unwrap();
        let output = driver_json(
            "settings-write",
            json!({"cwd": cwd, "agentDir": agent_path, "ops": [{"name": "setTheme", "args": ["pi"]}]}),
        );
        assert!(
            output["errors"].as_array().unwrap().iter().any(|error| {
                error["message"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("Lock file is already being held")
            }),
            "{output}"
        );
        assert_eq!(fs::read_to_string(&settings_path).unwrap(), "{}");
        drop(settings_lock);

        let trust_path = agent_path.join("trust.json");
        fs::write(&trust_path, "{}").unwrap();
        let trust_lock = FileLock::acquire(&trust_path, &trust_lock_options(&trust_path)).unwrap();
        let output = driver_json(
            "trust-set",
            json!({"agentDir": agent_path, "cwd": cwd, "decision": true}),
        );
        assert_eq!(output["ok"], Value::Bool(false), "{output}");
        assert!(
            output["error"]
                .as_str()
                .unwrap_or_default()
                .contains("Lock file is already being held"),
            "{output}"
        );
        assert_eq!(fs::read_to_string(&trust_path).unwrap(), "{}");
        drop(trust_lock);
    }

    #[test]
    fn pi_auth_write_waits_for_ovo_lock_release() {
        if !require_node() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let auth_path = temp.path().join("auth.json");
        fs::write(&auth_path, "{}").unwrap();
        let lock = FileLock::acquire(&auth_path, &auth_lock_options()).unwrap();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            drop(lock);
        });
        let output = driver_json(
            "auth-modify",
            json!({"authPath": auth_path, "provider": "pi", "credential": {"type":"api_key","key":"k"}}),
        );
        assert_eq!(output, json!({"ok": true}));
        let text = fs::read_to_string(&auth_path).unwrap();
        assert!(text.contains("\"pi\""), "{text}");
    }

    #[test]
    fn ovo_writes_fail_while_pi_holds_settings_and_trust_locks() {
        if !require_node() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let agent_path = temp.path().join("agent");
        let cwd = temp.path().join("project");
        fs::create_dir_all(&agent_path).unwrap();
        fs::create_dir_all(&cwd).unwrap();
        let settings_path = agent_path.join("settings.json");
        fs::write(&settings_path, "{}").unwrap();
        let mut settings_child = hold_lock(&settings_path, false, None, 1000);
        let agent = AgentDir::new(agent_path.clone());
        let mut settings = SettingsManager::load(&agent, &cwd, true);
        let error = settings.set_theme("ovo").unwrap_err();
        assert!(
            matches!(error, SettingsWriteError::Lock(LockError::Held { .. })),
            "{error:?}"
        );
        assert_eq!(fs::read_to_string(&settings_path).unwrap(), "{}");
        assert!(settings_child.wait().unwrap().success());

        let trust_path = agent_path.join("trust.json");
        fs::write(&trust_path, "{}").unwrap();
        let trust_lock_path = PathBuf::from(format!("{}.lock", trust_path.display()));
        let mut trust_child = hold_lock(&trust_path, false, Some(&trust_lock_path), 1000);
        let error = TrustStore::new(&agent).set(&cwd, Some(true)).unwrap_err();
        assert!(
            matches!(
                error,
                crate::trust::TrustError::Lock {
                    source: LockError::Held { .. },
                    ..
                }
            ),
            "{error:?}"
        );
        assert_eq!(fs::read_to_string(&trust_path).unwrap(), "{}");
        assert!(trust_child.wait().unwrap().success());
    }

    #[test]
    fn ovo_auth_write_waits_for_pi_lock_release() {
        if !require_node() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let auth_path = temp.path().join("auth.json");
        fs::write(&auth_path, "{}").unwrap();
        let mut child = hold_lock(&auth_path, true, None, 500);
        AuthStore::new(&auth_path)
            .set(
                "ovo",
                ovo_ai::auth::Credential::ApiKey(ovo_ai::auth::ApiKeyCredential {
                    key: Some(secrecy::SecretString::from("k".to_owned())),
                    env: None,
                }),
            )
            .unwrap();
        assert!(child.wait().unwrap().success());
        let text = fs::read_to_string(&auth_path).unwrap();
        assert!(text.contains("\"ovo\""), "{text}");
    }
}
