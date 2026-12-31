// Ported from earendil-works/pi packages/coding-agent/src/utils/shell.ts (MIT).
//! Process execution interfaces used by shell tools.

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;
use std::time::Duration;

use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use tokio_util::sync::CancellationToken;

use crate::{DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES};

#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
))]
mod linux;
mod local;
#[cfg(target_os = "macos")]
mod macos;
mod shell;

pub use local::LocalExecutor;
pub use shell::{CommandTransport, ShellConfig, resolve_shell_config};

/// A running process as a stream of output and one terminal exit item.
pub type ExecRun = BoxStream<'static, ExecEvent>;

/// Duplex program execution. Drop stdin to request EOF and drain output
/// through `Exit` to wait for cleanup. Dropping output cancels the run.
pub struct StdioRun {
    /// Bounded queue serviced independently of output.
    pub stdin: tokio::sync::mpsc::Sender<Bytes>,
    /// Separate stdout and stderr events, followed by the exit status.
    pub output: ExecRun,
}

impl std::fmt::Debug for StdioRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioRun").finish_non_exhaustive()
    }
}

/// Process executor backend.
pub trait Executor: Send + Sync + 'static {
    /// Opt in only if the backend enforces requested sandbox policies or refuses execution.
    fn accepts_sandbox_policy(&self) -> bool {
        false
    }

    /// Start one command execution.
    fn exec(&self, request: ExecRequest) -> ExecRun;

    /// Launch a direct program with writable stdin under the same policy as `exec`.
    fn open_stdio(&self, request: ExecRequest) -> BoxFuture<'static, Result<StdioRun, ExecError>>;
}

/// One execution stream item. Items after `Exit` are never polled; dropping
/// the stream before `Exit` kills the process tree.
#[derive(Debug)]
#[non_exhaustive]
pub enum ExecEvent {
    /// Bytes received on stdout (or merged stdout/stderr for shell commands).
    Output(Bytes),
    /// Bytes received on stderr for direct program commands.
    Stderr(Bytes),
    /// Terminal process status or execution failure.
    Exit(Result<ExecExit, ExecError>),
}

impl ExecEvent {
    /// Whether this event from a [`StdioRun`] confirms process cleanup.
    /// A failed wait must be reported as [`ExecError::Backend`] even when
    /// cancellation, timeout or a write error initiated shutdown.
    #[must_use]
    pub const fn confirms_stdio_cleanup(&self) -> bool {
        matches!(
            self,
            Self::Exit(
                Ok(_)
                    | Err(ExecError::Aborted
                        | ExecError::TimedOut { .. }
                        | ExecError::StdinWrite(_))
            )
        )
    }
}

/// The command an executor runs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecCommand {
    /// Run command text through a shell.
    Shell {
        /// Shell selection.
        shell: Shell,
        /// Shell command text.
        command: String,
    },
    /// Run one program directly without a shell.
    Program {
        /// Program executable or command name.
        program: PathBuf,
        /// Program arguments.
        args: Vec<String>,
    },
}

/// One command execution request.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ExecRequest {
    /// Command invocation.
    pub command: ExecCommand,
    /// Execution policy.
    pub policy: ExecPolicy,
    /// Cancellation token.
    pub signal: CancellationToken,
}

impl ExecRequest {
    /// Construct a request.
    #[must_use]
    pub const fn new(command: ExecCommand, policy: ExecPolicy, signal: CancellationToken) -> Self {
        Self {
            command,
            policy,
            signal,
        }
    }
}

/// Shell selection.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Shell {
    /// Bash, optionally at an explicit path.
    Bash {
        /// Optional explicit executable path.
        path: Option<PathBuf>,
    },
    /// PowerShell (available on Windows only).
    PowerShell,
}

/// Process and descendant restrictions. Reads and execution remain unrestricted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Existing canonical absolute directories, excluding the filesystem root.
    /// Empty grants no directory writes.
    pub writable_roots: Vec<PathBuf>,
    /// Leave networking unrestricted. Defaults to denying even loopback.
    pub allow_network: bool,
}

/// Execution policy.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ExecPolicy {
    /// Working directory.
    pub cwd: PathBuf,
    /// Environment construction.
    pub env: ExecEnv,
    /// Optional wall-clock timeout.
    pub timeout: Option<Duration>,
    /// How long to keep reading stdio after the shell itself exited while a
    /// detached descendant still holds the pipes open. Re-armed on every
    /// chunk, so an actively writing descendant keeps the run alive while a
    /// quiet inherited handle still releases it (upstream
    /// `EXIT_STDIO_GRACE_MS` in `utils/child-process.ts`). Duplex runs use
    /// one fixed drain window after reap so inherited pipes cannot stall shutdown.
    pub exit_stdio_grace: Duration,
    /// Consumer-side output retention policy.
    pub output: OutputPolicy,
    /// Process kill policy.
    pub kill: KillPolicy,
    /// Required process sandbox, or unrestricted execution when absent.
    pub sandbox: Option<SandboxPolicy>,
}

/// Upstream `EXIT_STDIO_GRACE_MS` (`utils/child-process.ts`).
const EXIT_STDIO_GRACE: Duration = Duration::from_millis(100);

impl ExecPolicy {
    /// Construct a policy for `cwd` with default environment, output, and kill behavior.
    #[must_use]
    pub fn new(cwd: PathBuf) -> Self {
        Self {
            cwd,
            env: ExecEnv::default(),
            timeout: None,
            exit_stdio_grace: EXIT_STDIO_GRACE,
            output: OutputPolicy::default(),
            kill: KillPolicy::default(),
            sandbox: None,
        }
    }
}

/// Environment construction for a shell child.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExecEnv {
    /// Base environment.
    pub base: EnvBase,
    /// Directory prepended to `PATH`.
    pub path_prepend: Option<PathBuf>,
    /// Keys removed after path construction using the host's environment-name rules.
    pub remove: Vec<String>,
    /// Keys set after removals.
    pub set: Vec<(String, String)>,
}

/// Base environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvBase {
    /// Inherit the current process environment.
    #[default]
    Inherit,
    /// Use exactly these entries.
    Explicit(Vec<(OsString, OsString)>),
}

impl ExecEnv {
    #[cfg(any(windows, test))]
    pub(crate) fn var_os(&self, name: &str) -> Option<OsString> {
        if let Some((_, value)) = self
            .set
            .iter()
            .rev()
            .find(|(key, _)| env_key_matches(std::ffi::OsStr::new(key), name))
        {
            return Some(OsString::from(value));
        }
        if self
            .remove
            .iter()
            .any(|key| env_key_matches(std::ffi::OsStr::new(key), name))
        {
            return None;
        }
        match &self.base {
            EnvBase::Inherit => std::env::var_os(name),
            EnvBase::Explicit(entries) => entries
                .iter()
                .rev()
                .find(|(key, _)| env_key_matches(key, name))
                .map(|(_, value)| value.clone()),
        }
    }

    /// Use the command's native key comparison for both removal and replacement:
    /// case-insensitive on Windows, exact native bytes on Unix.
    fn apply(&self, process: &mut std::process::Command) {
        process.env_clear();
        match &self.base {
            EnvBase::Inherit => process.envs(std::env::vars_os()),
            EnvBase::Explicit(entries) => process.envs(entries.iter().map(|(k, v)| (k, v))),
        };
        if let Some(prepend) = &self.path_prepend {
            prepend_path(process, prepend.as_os_str());
        }
        for key in &self.remove {
            process.env_remove(key);
        }
        process.envs(self.set.iter().map(|(k, v)| (k, v)));
    }
}

#[cfg(any(windows, test))]
fn env_key_matches(key: &std::ffi::OsStr, name: &str) -> bool {
    if cfg!(windows) {
        key.eq_ignore_ascii_case(name)
    } else {
        key == name
    }
}

fn prepend_path(process: &mut std::process::Command, prepend: &std::ffi::OsStr) {
    let Some((key, Some(path))) = process
        .get_envs()
        .find(|(key, _)| key.eq_ignore_ascii_case("path"))
    else {
        process.env("PATH", prepend);
        return;
    };
    if std::env::split_paths(path).any(|entry| entry.as_os_str() == prepend) {
        return;
    }
    let mut combined = prepend.to_owned();
    if !path.is_empty() {
        combined.push(if cfg!(windows) { ";" } else { ":" });
        combined.push(path);
    }
    let path_key = key.to_owned();
    process.env(path_key, combined);
}

/// Consumer-side output retention policy. The executor forwards every byte;
/// consumers apply these caps and spill through the crate accumulator built
/// from this same value.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputPolicy {
    /// Maximum retained lines.
    pub max_lines: usize,
    /// Maximum retained bytes.
    pub max_bytes: usize,
    /// Directory for full-output spill files.
    pub spill_dir: PathBuf,
    /// Spill-file name prefix.
    pub spill_prefix: String,
}

impl Default for OutputPolicy {
    fn default() -> Self {
        Self {
            max_lines: DEFAULT_MAX_LINES,
            max_bytes: DEFAULT_MAX_BYTES,
            spill_dir: std::env::temp_dir(),
            spill_prefix: String::from("pi-bash"),
        }
    }
}

/// How a process is killed on cancellation or timeout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum KillPolicy {
    /// Kill the whole process tree. On Unix the child is a process-group
    /// leader; on Windows `taskkill /F /T` is used (unverified on Windows).
    #[default]
    ProcessTree,
}

/// Process exit status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExecExit {
    /// Exit code. Local execution always resolves one: the exit code, else
    /// `128 + signal`, else `1`.
    pub code: Option<i32>,
}

impl ExecExit {
    /// Construct an exit status.
    #[must_use]
    pub const fn new(code: Option<i32>) -> Self {
        Self { code }
    }
}

/// Execution failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExecError {
    /// Cancelled before or during execution.
    #[error("aborted")]
    Aborted,
    /// The requested sandbox could not be established.
    #[error("Process sandbox unavailable. Command blocked.")]
    SandboxUnavailable,
    /// Execution exceeded its timeout.
    #[error("timeout:{}", crate::exec::format_timeout_secs(*timeout))]
    TimedOut {
        /// Configured timeout.
        timeout: Duration,
        /// Shell status when it had already exited.
        shell_exit: Option<ShellExit>,
    },
    /// Working directory does not exist.
    #[error("Working directory does not exist: {cwd}\nCannot execute {shell_name} commands.")]
    WorkingDirectoryMissing {
        /// Missing working directory.
        cwd: PathBuf,
        /// Display shell name.
        shell_name: String,
    },
    /// Shell resolution failed.
    #[error(transparent)]
    Shell(ShellError),
    /// Spawning the shell failed.
    #[error("spawn {program} {}", crate::node_error::errno_name(source))]
    Spawn {
        /// Program being spawned.
        program: PathBuf,
        /// Operating-system error.
        source: io::Error,
    },
    /// Delivery to stdin failed, but the process was reaped. Some bytes may have been delivered.
    #[error("stdin write failed: {0}")]
    StdinWrite(io::ErrorKind),
    /// Backend-specific failure text.
    #[error("{0}")]
    Backend(String),
}

pub(crate) fn format_timeout_secs(timeout: Duration) -> String {
    ovo_ai::text::js_number_to_string(timeout.as_secs_f64())
}

/// Shell exit observed while a timeout kill was being delivered.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ShellExit {
    /// Shell exit code.
    pub exit_code: i32,
    /// Seconds after execution start, `Math.round(ms / 100) / 10`.
    pub after_seconds: f64,
}

/// Shell resolution failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ShellError {
    /// Explicit shell path does not exist.
    #[error("Custom shell path not found: {}", .0.display())]
    CustomShellNotFound(PathBuf),
    /// PowerShell is unavailable on this platform.
    #[error("The powershell tool is only available on Windows.")]
    PowerShellUnavailable,
    /// No PowerShell executable was found on Windows.
    #[error(
        "No PowerShell executable found. Install PowerShell or add powershell.exe/pwsh.exe to PATH."
    )]
    NoPowerShell,
    /// No usable bash was found on Windows.
    #[error("No bash shell found. Options:
  1. Install Git for Windows: https://git-scm.com/download/win
  2. Add your bash to PATH (Cygwin, MSYS2, etc.)
  3. Set shellPath in settings.json

Searched Git Bash in:
{}
  the Git for Windows installation of git.exe on PATH", .searched.iter().map(|path| format!("  {path}")).collect::<Vec<_>>().join("
"))]
    NoBash {
        /// Locations or commands searched.
        searched: Vec<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built_env(env: &ExecEnv) -> Vec<(OsString, OsString)> {
        let mut command = std::process::Command::new("probe");
        env.apply(&mut command);
        command
            .get_envs()
            .filter_map(|(key, value)| Some((key.to_owned(), value?.to_owned())))
            .collect()
    }

    #[test]
    fn environment_prepends_path_then_removes_and_sets() {
        let env = ExecEnv {
            base: EnvBase::Explicit(vec![
                (OsString::from("path"), OsString::from("/one:/two")),
                (OsString::from("DROP"), OsString::from("x")),
                (OsString::from("SET"), OsString::from("old")),
            ]),
            path_prepend: Some(PathBuf::from("/bin-first")),
            remove: vec![String::from("DROP")],
            set: vec![(String::from("SET"), String::from("new"))],
        };
        let built = built_env(&env);
        assert!(built.contains(&(
            OsString::from("path"),
            OsString::from(if cfg!(windows) {
                "/bin-first;/one:/two"
            } else {
                "/bin-first:/one:/two"
            })
        )));
        assert!(!built.iter().any(|(key, _)| key == "DROP"));
        assert!(built.contains(&(OsString::from("SET"), OsString::from("new"))));
    }

    #[cfg(unix)]
    #[test]
    fn removal_does_not_fold_distinct_native_keys() {
        use std::os::unix::ffi::OsStringExt as _;

        let entries = vec![
            (
                OsString::from_vec(b"name-\xff".to_vec()),
                OsString::from("native"),
            ),
            (OsString::from("other"), OsString::from("lowercase")),
        ];
        let env = ExecEnv {
            base: EnvBase::Explicit(entries.clone()),
            remove: vec!["name-\u{fffd}".into(), "OTHER".into()],
            ..ExecEnv::default()
        };
        assert_eq!(built_env(&env), entries);
    }

    #[test]
    fn environment_does_not_duplicate_path_entry() {
        let path = if cfg!(windows) {
            "/bin-first;/one"
        } else {
            "/bin-first:/one"
        };
        let env = ExecEnv {
            base: EnvBase::Explicit(vec![(OsString::from("PATH"), OsString::from(path))]),
            path_prepend: Some(PathBuf::from("/bin-first")),
            remove: Vec::new(),
            set: Vec::new(),
        };
        assert_eq!(
            built_env(&env),
            vec![(OsString::from("PATH"), OsString::from(path))]
        );
    }

    #[test]
    fn var_os_respects_set_remove_and_base_precedence() {
        let env = ExecEnv {
            base: EnvBase::Explicit(vec![
                (OsString::from("KEEP"), OsString::from("first")),
                (OsString::from("KEEP"), OsString::from("second")),
                (OsString::from("DROP"), OsString::from("base")),
                (OsString::from("OVERRIDE"), OsString::from("base")),
            ]),
            path_prepend: None,
            remove: vec![String::from("DROP"), String::from("OVERRIDE")],
            set: vec![
                (String::from("OVERRIDE"), String::from("first")),
                (String::from("OVERRIDE"), String::from("final")),
            ],
        };
        assert_eq!(env.var_os("KEEP"), Some(OsString::from("second")));
        assert_eq!(env.var_os("DROP"), None);
        assert_eq!(env.var_os("OVERRIDE"), Some(OsString::from("final")));
        assert_eq!(env.var_os("MISSING"), None);
    }
}
