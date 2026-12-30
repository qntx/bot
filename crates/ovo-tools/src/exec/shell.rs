// Ported from earendil-works/pi packages/coding-agent/src/core/tools/powershell.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/shell.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/powershell-config.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/windows-shell-config.test.ts (MIT).
//! Shell discovery and command transport.

use std::path::{Path, PathBuf};

use crate::exec::ShellError;

/// Environment variable carrying the command for [`CommandTransport::Env`].
pub(crate) const SHELL_COMMAND_ENV_VAR: &str = "PI_BASH_COMMAND";

/// The exact command runner used for Windows bash builds.
pub(crate) const WINDOWS_ENV_COMMAND_RUNNER: &str = ": \"${PI_BASH_COMMAND?pi: the command was not passed in PI_BASH_COMMAND}\"; eval -- \"unset PI_BASH_COMMAND; $PI_BASH_COMMAND\"";

/// Resolved shell invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ShellConfig {
    /// Executable path.
    pub shell: PathBuf,
    /// Arguments before the command for argv transport.
    pub args: Vec<String>,
    /// How the command reaches the shell.
    pub transport: CommandTransport,
}

/// How the command reaches the shell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CommandTransport {
    /// Append the command after the shell arguments.
    #[default]
    Argv,
    /// Write the command to standard input.
    Stdin,
    /// Pass the command in `PI_BASH_COMMAND`.
    Env,
}

fn shell_path_exists(path: &Path) -> bool {
    #[cfg(unix)]
    {
        rustix::fs::access(path, rustix::fs::Access::EXISTS).is_ok()
    }
    #[cfg(not(unix))]
    {
        // This uses `try_exists` rather than upstream's access(F_OK); Windows
        // Store-alias behavior is unverified in this port.
        path.try_exists().unwrap_or(false)
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "shell lookup already runs on a blocking thread, and the upstream five-second subprocess timeout requires synchronous polling"
)]
fn command_output_with_timeout(
    command: &mut std::process::Command,
) -> Option<std::process::Output> {
    command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command.spawn().ok()?;
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) if started.elapsed() >= std::time::Duration::from_secs(5) => {
                drop(child.kill());
                drop(child.wait_with_output());
                return None;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(_) => return None,
        }
    }
}

fn find_executable_on_path(executable: &str) -> Option<PathBuf> {
    let program = if cfg!(windows) { "where" } else { "which" };
    let output = command_output_with_timeout(std::process::Command::new(program).arg(executable))?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first = stdout.trim().lines().next()?;
    if first.is_empty() {
        return None;
    }
    let path = PathBuf::from(first);
    if cfg!(windows) && !shell_path_exists(&path) {
        return None;
    }
    Some(path)
}

/// Convert the POSIX shell reported by Git for Windows to its Bash launcher.
fn git_bash_from_git_shell(git_shell: &str) -> Option<PathBuf> {
    const SUFFIX: &str = "\\usr\\bin\\sh.exe";

    let normalized = git_shell.replace('/', "\\");
    if !normalized.to_lowercase().ends_with(SUFFIX) {
        return None;
    }
    let root = normalized[..normalized.len() - SUFFIX.len()].trim_end_matches('\\');
    if root.is_empty() {
        return None;
    }
    Some(PathBuf::from(format!("{root}\\bin\\bash.exe")))
}

fn find_git_bash_of_git_on_path() -> Option<PathBuf> {
    let git = find_executable_on_path("git.exe")?;
    let output = command_output_with_timeout(
        std::process::Command::new(git).args(["var", "GIT_SHELL_PATH"]),
    )?;
    if !output.status.success() {
        return None;
    }
    let git_shell = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let bash = git_bash_from_git_shell(&git_shell)?;
    shell_path_exists(&bash).then_some(bash)
}

fn normalize_windows_literal(path: &str) -> String {
    path.replace('/', "\\").to_lowercase()
}

#[cfg(any(windows, test))]
fn windows_join(parts: &[&str]) -> String {
    parts
        .iter()
        .filter(|part| !part.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join("\\")
        .replace('/', "\\")
}

#[cfg(any(windows, test))]
fn is_legacy_wsl_bash_path_for(path: &str, system_root: Option<&str>) -> bool {
    let normalized = normalize_windows_literal(path);
    if let Some(root) = system_root {
        let bytes = root.as_bytes();
        if bytes.len() < 3
            || !bytes.first().is_some_and(u8::is_ascii_alphabetic)
            || bytes.get(1) != Some(&b':')
            || !matches!(bytes.get(2), Some(b'\\' | b'/'))
        {
            return false;
        }
        let root = normalize_windows_literal(root);
        return ["system32", "sysnative"]
            .iter()
            .any(|directory| normalized == windows_join(&[&root, directory, "bash.exe"]));
    }
    let bytes = normalized.as_bytes();
    bytes.len() > 3
        && bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(1) == Some(&b':')
        && normalized
            .get(2..)
            .is_some_and(|rest| rest.starts_with("\\windows\\"))
        && (normalized.ends_with("\\system32\\bash.exe")
            || normalized.ends_with("\\sysnative\\bash.exe"))
}

#[expect(
    clippy::missing_const_for_fn,
    reason = "the Windows implementation reads SystemRoot"
)]
fn is_legacy_wsl_bash_path(path: &Path) -> bool {
    #[cfg(windows)]
    {
        let root = std::env::var("SystemRoot").ok();
        return is_legacy_wsl_bash_path_for(&path.to_string_lossy(), root.as_deref());
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

fn is_windows_bash_path(path: &Path) -> bool {
    let normalized = normalize_windows_literal(&path.to_string_lossy());
    let segments = normalized.split('\\').collect::<Vec<_>>();
    let name = segments.last().copied().unwrap_or_default();
    (name == "bash.exe" || name == "bash") && !segments.contains(&"windowsapps")
}

fn bash_config_for(shell: PathBuf, legacy_wsl: bool, windows: bool) -> ShellConfig {
    if legacy_wsl {
        return ShellConfig {
            shell,
            args: vec![String::from("-s")],
            transport: CommandTransport::Stdin,
        };
    }
    if windows && is_windows_bash_path(&shell) {
        return ShellConfig {
            shell,
            args: vec![String::from("-c"), String::from(WINDOWS_ENV_COMMAND_RUNNER)],
            transport: CommandTransport::Env,
        };
    }
    ShellConfig {
        shell,
        args: vec![String::from("-c")],
        transport: CommandTransport::Argv,
    }
}

fn bash_config(shell: PathBuf) -> ShellConfig {
    let legacy_wsl = is_legacy_wsl_bash_path(&shell);
    bash_config_for(shell, legacy_wsl, cfg!(windows))
}

fn choose_windows_shell<K, G, B>(
    known_git_bash: K,
    git_on_path_bash: G,
    bash_on_path: B,
    searched: Vec<String>,
) -> Result<PathBuf, ShellError>
where
    K: FnOnce() -> Option<PathBuf>,
    G: FnOnce() -> Option<PathBuf>,
    B: FnOnce() -> Option<PathBuf>,
{
    if let Some(path) = known_git_bash() {
        return Ok(path);
    }
    if let Some(path) = git_on_path_bash() {
        return Ok(path);
    }
    if let Some(path) = bash_on_path() {
        return Ok(path);
    }
    Err(windows_no_bash(searched))
}

const fn windows_no_bash(searched: Vec<String>) -> ShellError {
    ShellError::NoBash { searched }
}

fn windows_shell_config() -> Result<ShellConfig, ShellError> {
    let mut paths = Vec::new();
    if let Some(program_files) = std::env::var_os("ProgramFiles") {
        paths.push(format!(
            "{}\\Git\\bin\\bash.exe",
            program_files.to_string_lossy()
        ));
    }
    if let Some(program_files) = std::env::var_os("ProgramFiles(x86)") {
        paths.push(format!(
            "{}\\Git\\bin\\bash.exe",
            program_files.to_string_lossy()
        ));
    }
    // Git Bash of git on PATH intentionally precedes generic bash.exe: the
    // generic lookup usually finds the legacy WSL launcher first. Closures
    // preserve upstream's short-circuiting discovery order.
    choose_windows_shell(
        || {
            paths
                .iter()
                .map(PathBuf::from)
                .find(|path| shell_path_exists(path))
        },
        find_git_bash_of_git_on_path,
        || find_executable_on_path("bash.exe"),
        paths.clone(),
    )
    .map(bash_config)
}

/// Resolve the shell configuration using upstream's order: explicit path,
/// Windows Git Bash discovery, then on Unix `/bin/bash`, `bash` on PATH, and
/// finally `sh`.
///
/// # Errors
/// Returns [`ShellError`] when an explicit path does not exist or Windows has
/// no bash installation.
pub fn resolve_shell_config(custom: Option<&Path>) -> Result<ShellConfig, ShellError> {
    if let Some(custom) = custom {
        if shell_path_exists(custom) {
            return Ok(bash_config(custom.to_path_buf()));
        }
        return Err(ShellError::CustomShellNotFound(custom.to_path_buf()));
    }
    if cfg!(windows) {
        return windows_shell_config();
    }
    let bin_bash = PathBuf::from("/bin/bash");
    if shell_path_exists(&bin_bash) {
        return Ok(bash_config(bin_bash));
    }
    if let Some(path) = find_executable_on_path("bash") {
        return Ok(bash_config(path));
    }
    Ok(ShellConfig {
        shell: PathBuf::from("sh"),
        args: vec![String::from("-c")],
        transport: CommandTransport::Argv,
    })
}

/// PowerShell arguments used by upstream.
#[cfg(any(windows, test))]
pub(crate) const POWERSHELL_ARGS: [&str; 5] = [
    "-NoProfile",
    "-NonInteractive",
    "-ExecutionPolicy",
    "Bypass",
    "-Command",
];

#[cfg(any(windows, test))]
fn powershell_config(shell: PathBuf) -> ShellConfig {
    ShellConfig {
        shell,
        args: POWERSHELL_ARGS
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect(),
        transport: CommandTransport::Argv,
    }
}

/// Pure Windows PowerShell lookup order.
#[cfg(any(windows, test))]
pub(crate) fn select_powershell_shell(
    pwsh_on_path: Option<PathBuf>,
    program_files_pwsh: Option<PathBuf>,
    powershell_on_path: Option<PathBuf>,
    system_powershell: Option<PathBuf>,
) -> Result<ShellConfig, ShellError> {
    pwsh_on_path
        .or(program_files_pwsh)
        .or(powershell_on_path)
        .or(system_powershell)
        .map(powershell_config)
        .ok_or(ShellError::NoPowerShell)
}

/// Resolve PowerShell in upstream's Windows lookup order.
#[expect(
    clippy::missing_const_for_fn,
    reason = "the Windows branch performs environment and executable lookups; only the non-Windows compilation is trivially const"
)]
pub(crate) fn resolve_powershell_config() -> Result<ShellConfig, ShellError> {
    if !cfg!(windows) {
        return Err(ShellError::PowerShellUnavailable);
    }
    #[cfg(not(windows))]
    {
        Err(ShellError::PowerShellUnavailable)
    }
    #[cfg(windows)]
    {
        let pwsh = find_executable_on_path("pwsh.exe");
        let program_files_pwsh = std::env::var_os("ProgramFiles")
            .map(|program_files| {
                PathBuf::from(program_files)
                    .join("PowerShell")
                    .join("7")
                    .join("pwsh.exe")
            })
            .filter(|path| shell_path_exists(path));
        let powershell = find_executable_on_path("powershell.exe");
        let system_powershell = std::env::var_os("SystemRoot")
            .map(|root| {
                PathBuf::from(root)
                    .join("System32")
                    .join("WindowsPowerShell")
                    .join("v1.0")
                    .join("powershell.exe")
            })
            .filter(|path| shell_path_exists(path));
        select_powershell_shell(pwsh, program_files_pwsh, powershell, system_powershell)
    }
}

/// UTF-8 output prelude prepended to every PowerShell command.
pub(crate) const POWERSHELL_UTF8_OUTPUT_PREFIX: &str =
    "try { [Console]::OutputEncoding=[System.Text.Encoding]::UTF8 } catch {}\n";

/// Windows PowerShell 5.1 exit-status correction suffix.
pub(crate) const WINDOWS_POWERSHELL_EXIT_SUFFIX: &str = "\n;\nif ($?) { exit 0 }\nif (($LASTEXITCODE -eq 0) -and (\"$($Error[0].FullyQualifiedErrorId)\" -like \"NativeCommandError*\")) { exit 0 }\nexit 1";

/// Whether upstream appends the PowerShell 5.1 exit suffix.
pub(crate) fn powershell_uses_exit_suffix(shell_name: &str, command: &str) -> bool {
    shell_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(shell_name)
        .eq_ignore_ascii_case("powershell.exe")
        && !command.ends_with('`')
}

/// Build the command sent to PowerShell.
pub(crate) fn powershell_command(shell: &Path, command: &str) -> String {
    let shell_name = shell.to_string_lossy();
    let suffix = if powershell_uses_exit_suffix(&shell_name, command) {
        WINDOWS_POWERSHELL_EXIT_SUFFIX
    } else {
        ""
    };
    format!("{POWERSHELL_UTF8_OUTPUT_PREFIX}{command}{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_wsl_paths_match_system_root_and_fallback_literals() {
        assert!(is_legacy_wsl_bash_path_for(
            "C:\\Windows\\System32\\bash.exe",
            Some("C:\\Windows")
        ));
        assert!(is_legacy_wsl_bash_path_for(
            "c:/windows/sysnative/bash.exe",
            Some("C:\\Windows")
        ));
        assert!(!is_legacy_wsl_bash_path_for(
            "D:\\Windows\\System32\\bash.exe",
            Some("C:\\Windows")
        ));
        assert!(is_legacy_wsl_bash_path_for(
            "C:\\Windows\\System32\\bash.exe",
            None
        ));
        assert!(is_legacy_wsl_bash_path_for(
            "D:\\Windows\\Sysnative\\bash.exe",
            None
        ));
        assert!(!is_legacy_wsl_bash_path_for(
            "C:\\Windows\\System32\\bash.exe",
            Some("not-a-drive")
        ));
    }

    #[test]
    fn windows_bash_path_excludes_windowsapps() {
        assert!(is_windows_bash_path(Path::new(
            "C:\\Program Files\\Git\\bin\\bash.exe"
        )));
        assert!(is_windows_bash_path(Path::new(
            "C:\\msys64\\usr\\bin\\bash"
        )));
        assert!(!is_windows_bash_path(Path::new(
            "C:\\Users\\x\\AppData\\Local\\Microsoft\\WindowsApps\\bash.exe"
        )));
    }

    #[test]
    fn windows_env_runner_is_the_upstream_literal() {
        assert_eq!(
            WINDOWS_ENV_COMMAND_RUNNER,
            ": \"${PI_BASH_COMMAND?pi: the command was not passed in PI_BASH_COMMAND}\"; eval -- \"unset PI_BASH_COMMAND; $PI_BASH_COMMAND\""
        );
    }

    #[test]
    fn windows_bash_uses_environment_command_transport() {
        let config = bash_config_for(
            PathBuf::from("C:\\Program Files\\Git\\bin\\bash.exe"),
            false,
            true,
        );
        assert_eq!(config.transport, CommandTransport::Env);
        assert_eq!(
            config.args,
            vec![String::from("-c"), String::from(WINDOWS_ENV_COMMAND_RUNNER)]
        );

        let wsl = bash_config_for(PathBuf::from("C:\\Windows\\System32\\bash.exe"), true, true);
        assert_eq!(wsl.transport, CommandTransport::Stdin);
        assert_eq!(wsl.args, vec![String::from("-s")]);

        let unix = bash_config_for(PathBuf::from("/bin/bash"), false, false);
        assert_eq!(unix.transport, CommandTransport::Argv);
        assert_eq!(unix.args, vec![String::from("-c")]);
    }

    #[test]
    fn git_bash_of_git_on_path_precedes_generic_bash() {
        let git = PathBuf::from("C:\\Tools\\Git\\bin\\bash.exe");
        let generic = PathBuf::from("C:\\Windows\\System32\\bash.exe");
        assert_eq!(
            choose_windows_shell(
                || None,
                || Some(git.clone()),
                || Some(generic.clone()),
                Vec::new()
            )
            .expect("git bash"),
            git
        );
        assert_eq!(
            choose_windows_shell(|| None, || None, || Some(generic.clone()), Vec::new())
                .expect("generic bash"),
            generic
        );
        assert!(matches!(
            choose_windows_shell(|| None, || None, || None, vec![String::from("known")]),
            Err(ShellError::NoBash { .. })
        ));
    }

    #[test]
    fn git_shell_paths_map_to_git_bash_launchers() {
        assert_eq!(
            git_bash_from_git_shell("C:\\Program Files\\Git\\usr\\bin\\sh.exe"),
            Some(PathBuf::from("C:\\Program Files\\Git\\bin\\bash.exe"))
        );
        assert_eq!(
            git_bash_from_git_shell("C:/Program Files/Git/usr/bin/sh.exe"),
            Some(PathBuf::from("C:\\Program Files\\Git\\bin\\bash.exe"))
        );
        assert_eq!(git_bash_from_git_shell("C:\\Git\\bin\\sh.exe"), None);
        assert_eq!(git_bash_from_git_shell("C:\\Git\\usr\\bin\\bash.exe"), None);
    }
}

#[cfg(test)]
mod powershell_tests {
    use std::path::PathBuf;

    use super::{
        POWERSHELL_ARGS, powershell_command, powershell_uses_exit_suffix, select_powershell_shell,
    };
    use crate::ShellError;

    #[expect(
        clippy::panic_in_result_fn,
        reason = "the test helper asserts the fixed PowerShell argument vector while propagating lookup failure"
    )]
    fn shell(
        pwsh_path: Option<&str>,
        program: Option<&str>,
        powershell_path: Option<&str>,
        system: Option<&str>,
    ) -> Result<String, ShellError> {
        select_powershell_shell(
            pwsh_path.map(PathBuf::from),
            program.map(PathBuf::from),
            powershell_path.map(PathBuf::from),
            system.map(PathBuf::from),
        )
        .map(|config| {
            assert_eq!(
                config.args,
                POWERSHELL_ARGS
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            );
            config.shell.to_string_lossy().into_owned()
        })
    }

    #[test]
    fn powershell_lookup_order_literals() {
        let pwsh7 = "D:\\Applications\\PowerShell\\7\\pwsh.exe";
        let windows_ps = "E:\\WinNT\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
        assert_eq!(
            shell(
                Some("E:\\Tools\\pwsh.exe"),
                Some(pwsh7),
                Some(windows_ps),
                Some(windows_ps)
            )
            .expect("pwsh"),
            "E:\\Tools\\pwsh.exe"
        );
        assert_eq!(
            shell(None, Some(pwsh7), Some(windows_ps), Some(windows_ps)).expect("program files"),
            pwsh7
        );
        assert_eq!(
            shell(
                None,
                None,
                Some("E:\\Tools\\powershell.exe"),
                Some(windows_ps)
            )
            .expect("path powershell"),
            "E:\\Tools\\powershell.exe"
        );
        assert_eq!(
            shell(None, None, None, Some(windows_ps)).expect("system powershell"),
            windows_ps
        );
        assert!(matches!(
            shell(None, None, None, None),
            Err(ShellError::NoPowerShell)
        ));
    }

    #[test]
    fn powershell_exit_suffix_only_for_51_without_trailing_backtick() {
        assert!(powershell_uses_exit_suffix(
            "C:\\Windows\\powershell.exe",
            "Get-ChildItem"
        ));
        assert!(!powershell_uses_exit_suffix(
            "C:\\Program Files\\PowerShell\\7\\pwsh.exe",
            "Get-ChildItem"
        ));
        assert!(!powershell_uses_exit_suffix(
            "C:\\Windows\\powershell.exe",
            "Get-ChildItem `"
        ));
        let command = powershell_command(
            std::path::Path::new("C:\\Windows\\powershell.exe"),
            "Get-ChildItem",
        );
        assert!(command.starts_with(
            "try { [Console]::OutputEncoding=[System.Text.Encoding]::UTF8 } catch {}\nGet-ChildItem"
        ));
        assert!(command.ends_with("exit 1"));
        let seven = powershell_command(std::path::Path::new("C:\\pwsh.exe"), "Get-ChildItem");
        assert!(!seven.contains("$LASTEXITCODE"));
    }
}
