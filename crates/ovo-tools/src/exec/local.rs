// Ported from earendil-works/pi packages/coding-agent/src/utils/child-process.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/shell.ts (MIT).
//! Local shell-process executor.

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::Stream;
use futures::future::BoxFuture;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::exec::shell::resolve_powershell_config;
use crate::exec::{
    CommandTransport, EnvBase, ExecError, ExecEvent, ExecExit, ExecRequest, ExecRun, Executor,
    KillPolicy, Shell, ShellExit, resolve_shell_config,
};

#[expect(
    clippy::disallowed_methods,
    reason = "Windows shutdown cleanup intentionally blocks like upstream spawnSync while polling for its two-second timeout"
)]
fn wait_child_with_timeout(child: &mut std::process::Child, timeout: Duration) -> bool {
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(None) if started.elapsed() >= timeout => return false,
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Ok(Some(_)) | Err(_) => return true,
        }
    }
}

fn kill_windows_tree(pid: u32, wait_for_taskkill: bool) {
    // Unverified on Windows: use the trusted System32 taskkill so cleanup does
    // not depend on PATH.
    let root = std::env::var_os("SystemRoot").map_or_else(
        || std::path::PathBuf::from("C:\\Windows"),
        std::path::PathBuf::from,
    );
    let spawned = std::process::Command::new(root.join("System32\\taskkill.exe"))
        .args(["/F", "/T", "/PID", &pid.to_string()])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    if wait_for_taskkill
        && let Ok(mut child) = spawned
        && !wait_child_with_timeout(&mut child, Duration::from_secs(2))
    {
        drop(child.kill());
        drop(child.wait());
    }
}

#[expect(
    clippy::cast_possible_wrap,
    reason = "process identifiers fit in i32 on every supported operating system"
)]
fn kill_process_tree(pid: u32, policy: KillPolicy, include_pid_fallback: bool) {
    if policy == KillPolicy::ProcessTree {
        #[cfg(unix)]
        {
            let Some(pid) = rustix::process::Pid::from_raw(pid as i32) else {
                return;
            };
            #[cfg(target_os = "macos")]
            {
                // macOS signals group members one at a time; stopping the
                // group first reduces the race in which a killed child
                // wakes its shell before the shell itself is signalled.
                let _stopped =
                    rustix::process::kill_process_group(pid, rustix::process::Signal::STOP);
            }
            if rustix::process::kill_process_group(pid, rustix::process::Signal::KILL).is_err()
                && include_pid_fallback
            {
                // Before the child is reaped its pid cannot have been reused.
                // After reap this fallback is unsafe and the group signal is
                // the only correct signal; ESRCH simply means nothing remains.
                let _killed = rustix::process::kill_process(pid, rustix::process::Signal::KILL);
            }
        }
        #[cfg(windows)]
        kill_windows_tree(pid, false);
    }
}

struct KillGuard {
    pid: u32,
    policy: KillPolicy,
    reaped: bool,
    armed: bool,
    tracked: Arc<StdMutex<HashSet<u32>>>,
}

impl KillGuard {
    fn new(pid: u32, policy: KillPolicy, tracked: Arc<StdMutex<HashSet<u32>>>) -> Self {
        tracked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(pid);
        Self {
            pid,
            policy,
            reaped: false,
            armed: true,
            tracked,
        }
    }

    fn kill(&self) {
        kill_process_tree(self.pid, self.policy, !self.reaped);
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        self.tracked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.pid);
        if self.armed {
            kill_process_tree(self.pid, self.policy, !self.reaped);
        }
    }
}

enum PipeBytes {
    Stdout(Bytes),
    Stderr(Bytes),
}

impl PipeBytes {
    fn into_event(self, separate_stderr: bool) -> ExecEvent {
        match self {
            Self::Stderr(bytes) if separate_stderr => ExecEvent::Stderr(bytes),
            Self::Stdout(bytes) | Self::Stderr(bytes) => ExecEvent::Output(bytes),
        }
    }
}

struct ExecRunStream {
    receiver: mpsc::UnboundedReceiver<PipeBytes>,
    separate_stderr: bool,
    driver: BoxFuture<'static, Result<ExecExit, ExecError>>,
    driver_done: bool,
    terminal_result: Option<Result<ExecExit, ExecError>>,
    terminal: bool,
}

fn receive_output(
    receiver: &mut mpsc::UnboundedReceiver<PipeBytes>,
    context: &mut Context<'_>,
) -> Poll<Option<PipeBytes>> {
    receiver.poll_recv(context)
}

impl ExecRunStream {
    fn finish_driver(
        &mut self,
        result: Result<ExecExit, ExecError>,
        context: &mut Context<'_>,
    ) -> Poll<Option<ExecEvent>> {
        if let Poll::Ready(Some(bytes)) = receive_output(&mut self.receiver, context) {
            self.terminal_result = Some(result);
            return Poll::Ready(Some(bytes.into_event(self.separate_stderr)));
        }
        self.terminal = true;
        Poll::Ready(Some(ExecEvent::Exit(result)))
    }
}

impl Stream for ExecRunStream {
    type Item = ExecEvent;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.terminal {
            return Poll::Ready(None);
        }
        if let Poll::Ready(Some(bytes)) = receive_output(&mut self.receiver, context) {
            return Poll::Ready(Some(bytes.into_event(self.separate_stderr)));
        }
        if let Some(result) = self.terminal_result.take() {
            self.terminal = true;
            return Poll::Ready(Some(ExecEvent::Exit(result)));
        }
        if !self.driver_done {
            if let Poll::Ready(result) = self.driver.as_mut().poll(context) {
                self.driver_done = true;
                return self.finish_driver(result, context);
            }
            if let Poll::Ready(Some(bytes)) = receive_output(&mut self.receiver, context) {
                return Poll::Ready(Some(bytes.into_event(self.separate_stderr)));
            }
            return Poll::Pending;
        }
        Poll::Ready(None)
    }
}

/// Executor running commands in local shell process trees.
#[derive(Clone, Debug, Default)]
pub struct LocalExecutor {
    pids: Arc<StdMutex<HashSet<u32>>>,
}

impl LocalExecutor {
    /// Construct an executor with its own tracked-process set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Kill every currently tracked shell process tree.
    pub fn kill_all(&self) {
        let pids = {
            let mut tracked = self
                .pids
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *tracked)
        };
        for pid in pids {
            if cfg!(windows) {
                kill_windows_tree(pid, true);
            } else {
                kill_process_tree(pid, KillPolicy::ProcessTree, true);
            }
        }
    }
}

fn exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    1
}

fn copy_read_bytes(buffer: &[u8], count: usize) -> Bytes {
    Bytes::copy_from_slice(buffer.get(..count).unwrap_or_default())
}

/// Node child-process pipes deliver at most their 64 KiB stream buffer per
/// `data` callback; user shell chunk events expose that granularity.
const PIPE_READ_BYTES: usize = 64 * 1024;

const fn resolved_timeout(seconds: Duration) -> Duration {
    seconds
}

impl Executor for LocalExecutor {
    fn accepts_sandbox_policy(&self) -> bool {
        true
    }

    fn exec(&self, request: ExecRequest) -> ExecRun {
        let (sender, receiver) = mpsc::unbounded_channel();
        let tracked = Arc::clone(&self.pids);
        let separate_stderr = matches!(request.command, crate::ExecCommand::Program { .. });
        let driver = Box::pin(async move { run_local(request, sender, tracked).await });
        Box::pin(ExecRunStream {
            receiver,
            separate_stderr,
            driver,
            driver_done: false,
            terminal_result: None,
            terminal: false,
        })
    }
}

#[expect(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    reason = "this function mirrors one upstream child-process state machine whose wait, pipe, timeout, cancellation, and idle-grace branches share local process state"
)]
async fn run_local(
    request: ExecRequest,
    sender: mpsc::UnboundedSender<PipeBytes>,
    tracked: Arc<StdMutex<HashSet<u32>>>,
) -> Result<ExecExit, ExecError> {
    if request.signal.is_cancelled() {
        return Err(ExecError::Aborted);
    }
    #[cfg(not(any(
        target_os = "macos",
        all(
            target_os = "linux",
            target_endian = "little",
            target_pointer_width = "64",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        )
    )))]
    if request.policy.sandbox.is_some() {
        return Err(ExecError::SandboxUnavailable);
    }
    let direct_program = matches!(request.command, crate::ExecCommand::Program { .. });
    let (config, command, shell_name) = match request.command.clone() {
        crate::exec::ExecCommand::Shell { shell, command } => {
            // Shell lookup uses synchronous `which`/`git` subprocesses upstream.
            // Running it in spawn_blocking keeps those short blocking calls off the
            // async worker while this future is being polled.
            let is_powershell = matches!(shell, Shell::PowerShell);
            let result = match shell {
                Shell::Bash { path } => (
                    tokio::task::spawn_blocking(move || resolve_shell_config(path.as_deref()))
                        .await,
                    "bash",
                ),
                Shell::PowerShell => (
                    tokio::task::spawn_blocking(resolve_powershell_config).await,
                    "powershell",
                ),
            };
            let (resolved, name) = result;
            let config = match resolved {
                Ok(Ok(config)) => config,
                Ok(Err(error)) => return Err(ExecError::Shell(error)),
                Err(error) => return Err(ExecError::Backend(error.to_string())),
            };
            let command = if is_powershell {
                crate::exec::shell::powershell_command(&config.shell, &command)
            } else {
                command
            };
            (config, command, String::from(name))
        }
        crate::exec::ExecCommand::Program { program, args } => {
            let name = program.to_string_lossy().into_owned();
            (
                crate::exec::ShellConfig {
                    shell: program,
                    args,
                    transport: CommandTransport::Argv,
                },
                String::new(),
                name,
            )
        }
    };
    #[cfg(target_os = "macos")]
    let mut process = match &request.policy.sandbox {
        Some(policy) => super::macos::command(policy, &config.shell).await?,
        None => Command::new(&config.shell),
    };
    #[cfg(not(target_os = "macos"))]
    let mut process = Command::new(&config.shell);
    let cwd_text = request.policy.cwd.to_string_lossy().into_owned();
    if crate::fs_access::access_exists(&cwd_text).await.is_err() {
        return Err(ExecError::WorkingDirectoryMissing {
            cwd: request.policy.cwd.clone(),
            shell_name,
        });
    }
    match config.transport {
        CommandTransport::Argv => {
            process.args(&config.args);
            if !direct_program {
                process.arg(&command);
            }
            process.stdin(std::process::Stdio::null());
        }
        CommandTransport::Stdin => {
            process.args(&config.args);
            process.stdin(std::process::Stdio::piped());
        }
        CommandTransport::Env => {
            process.args(&config.args);
            process.stdin(std::process::Stdio::null());
        }
    }
    process
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .current_dir(&request.policy.cwd);
    if matches!(request.policy.env.base, EnvBase::Explicit(_)) {
        process.env_clear();
    }
    for (key, value) in request.policy.env.build() {
        process.env(key, value);
    }
    if config.transport == CommandTransport::Env {
        process.env(crate::exec::shell::SHELL_COMMAND_ENV_VAR, &command);
    }
    #[cfg(unix)]
    process.process_group(0);
    #[cfg(target_os = "macos")]
    let wrapped = request.policy.sandbox.is_some();
    let spawn = move || -> Result<_, ExecError> {
        let child = process.spawn().map_err(|source| {
            #[cfg(target_os = "macos")]
            if wrapped {
                return ExecError::SandboxUnavailable;
            }
            ExecError::Spawn {
                program: config.shell,
                source,
            }
        })?;
        let guard = child
            .id()
            .map(|pid| KillGuard::new(pid, request.policy.kill, tracked));
        Ok((guard, child))
    };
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
    let (mut guard, mut child) = match request.policy.sandbox {
        Some(policy) => super::linux::spawn(policy, request.signal.clone(), spawn).await?,
        None => spawn()?,
    };
    #[cfg(not(all(
        target_os = "linux",
        target_endian = "little",
        target_pointer_width = "64",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )
    )))]
    let (mut guard, mut child) = spawn()?;

    let stdin_pipe = child.stdin.take();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();

    let write_command = command.clone();
    let mut stdin_write = Box::pin(async move {
        if let Some(mut pipe) = stdin_pipe {
            drop(pipe.write_all(write_command.as_bytes()).await);
        }
    });
    let mut stdin_done = false;
    let mut wait = Box::pin(child.wait());
    let mut stdout_buffer = vec![0u8; PIPE_READ_BYTES];
    let mut stderr_buffer = vec![0u8; PIPE_READ_BYTES];
    let mut stdout_ended = stdout.is_none();
    let mut stderr_ended = stderr.is_none();

    let started = tokio::time::Instant::now();
    let mut status = None;
    let mut shell_exit_after = None::<Duration>;
    let mut cancelled = false;
    let mut timed_out = false;
    let mut idle: Option<Pin<Box<tokio::time::Sleep>>> = None;
    let timeout_duration = request.policy.timeout.map(resolved_timeout);
    let exit_stdio_grace = request.policy.exit_stdio_grace;
    let mut timeout = timeout_duration.map(|duration| Box::pin(tokio::time::sleep(duration)));
    let cancel = request.signal.cancelled();
    tokio::pin!(cancel);

    loop {
        tokio::select! {
            result = &mut wait, if status.is_none() => {
                let value = result.map_err(|error| ExecError::Backend(error.to_string()))?;
                shell_exit_after = Some(started.elapsed());
                status = Some(value);
                if let Some(active) = &mut guard {
                    active.reaped = true;
                }
                if stdout_ended && stderr_ended {
                    break;
                }
                idle = Some(Box::pin(tokio::time::sleep(exit_stdio_grace)));
            }
            result = async {
                if let Some(pipe) = stdout.as_mut() {
                    pipe.read(&mut stdout_buffer).await
                } else {
                    std::future::pending::<std::io::Result<usize>>().await
                }
            }, if !stdout_ended => {
                match result {
                    Ok(0) | Err(_) => stdout_ended = true,
                    Ok(count) => {
                        drop(sender.send(PipeBytes::Stdout(copy_read_bytes(&stdout_buffer, count))));
                        if status.is_some() {
                            idle = Some(Box::pin(tokio::time::sleep(exit_stdio_grace)));
                        }
                    }
                }
                if status.is_some() && stdout_ended && stderr_ended {
                    break;
                }
            }
            result = async {
                if let Some(pipe) = stderr.as_mut() {
                    pipe.read(&mut stderr_buffer).await
                } else {
                    std::future::pending::<std::io::Result<usize>>().await
                }
            }, if !stderr_ended => {
                match result {
                    Ok(0) | Err(_) => stderr_ended = true,
                    Ok(count) => {
                        drop(sender.send(PipeBytes::Stderr(copy_read_bytes(&stderr_buffer, count))));
                        if status.is_some() {
                            idle = Some(Box::pin(tokio::time::sleep(exit_stdio_grace)));
                        }
                    }
                }
                if status.is_some() && stdout_ended && stderr_ended {
                    break;
                }
            }
            () = &mut stdin_write, if !stdin_done => {
                stdin_done = true;
            }
            () = &mut cancel, if !cancelled => {
                cancelled = true;
                if let Some(active) = &guard {
                    active.kill();
                }
            }
            () = async {
                if let Some(timeout) = &mut timeout { timeout.as_mut().await } else { std::future::pending::<()>().await }
            }, if !timed_out => {
                timed_out = true;
                if let Some(active) = &guard {
                    active.kill();
                }
            }
            () = async {
                if let Some(idle) = &mut idle { idle.as_mut().await } else { std::future::pending::<()>().await }
            }, if status.is_some() => {
                break;
            }
        }
    }

    let result = if cancelled || request.signal.is_cancelled() {
        Err(ExecError::Aborted)
    } else {
        let Some(status) = status else {
            return Err(ExecError::Backend(String::from(
                "process wait ended without a status",
            )));
        };
        let code = exit_code(status);
        if timed_out {
            let deadline = timeout_duration.unwrap_or_default();
            // A shell exit counts only if it was observed before the deadline.
            // Recording it in the timeout branch left that to `select!`, which
            // picks at random among ready branches: a shell whose exit was
            // observed in the same wake-up as the deadline was reported as
            // exited or not by chance, and when reported, with an
            // `after_seconds` past the deadline.
            let shell_exit = shell_exit_after
                .filter(|after| *after < deadline)
                .map(|after| ShellExit {
                    exit_code: code,
                    after_seconds: (after.as_secs_f64() * 10.0).round() / 10.0,
                });
            Err(ExecError::TimedOut {
                timeout: deadline,
                shell_exit,
            })
        } else {
            Ok(ExecExit { code: Some(code) })
        }
    };
    if let Some(active) = &mut guard {
        active.disarm();
    }
    result
}
