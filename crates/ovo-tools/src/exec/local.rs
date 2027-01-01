// Ported from earendil-works/pi packages/coding-agent/src/utils/child-process.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/shell.ts (MIT).
//! Local shell-process executor.

use std::borrow::Cow;
use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{Stream, StreamExt as _, stream};
use tokio::io::AsyncWriteExt as _;
use tokio::process::{Child, Command};
use tokio::sync::mpsc;
use tokio_util::io::ReaderStream;
use tokio_util::sync::CancellationToken;

use crate::exec::shell::resolve_powershell_config;
use crate::exec::{
    CommandTransport, ExecError, ExecEvent, ExecExit, ExecRequest, ExecRun, Executor, KillPolicy,
    Shell, ShellExit, StdioRun, resolve_shell_config,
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

fn pipes(
    child: &mut Child,
    eof: Option<CancellationToken>,
) -> Result<impl Stream<Item = PipeBytes> + Unpin + use<>, ExecError> {
    let mut stdout = ReaderStream::with_capacity(
        child.stdout.take().ok_or_else(missing_pipe)?,
        PIPE_READ_BYTES,
    );
    let stderr = ReaderStream::with_capacity(
        child.stderr.take().ok_or_else(missing_pipe)?,
        PIPE_READ_BYTES,
    );
    Ok(stream::select(
        stream::poll_fn(move |cx| match stdout.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(PipeBytes::Stdout(bytes))),
            Poll::Ready(_) => {
                if let Some(stop) = &eof {
                    stop.cancel();
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }),
        stderr.filter_map(|event| std::future::ready(event.ok().map(PipeBytes::Stderr))),
    ))
}

/// Node child-process pipes deliver at most their 64 KiB stream buffer per
/// `data` callback; user shell chunk events expose that granularity.
const PIPE_READ_BYTES: usize = 64 * 1024;

impl Executor for LocalExecutor {
    fn accepts_sandbox_policy(&self) -> bool {
        true
    }

    fn open_stdio(&self, request: ExecRequest) -> BoxFuture<'static, Result<StdioRun, ExecError>> {
        let tracked = Arc::clone(&self.pids);
        Box::pin(async move {
            if !matches!(request.command, crate::ExecCommand::Program { .. }) {
                return Err(ExecError::Backend("Expected a direct program".into()));
            }
            let (guard, mut child, _) = launch(&request, tracked, true).await?;
            let (stdin, input) = mpsc::channel(32);
            let stop = CancellationToken::new();
            let owner = stop.clone().drop_guard();
            let streams = pipes(&mut child, Some(stop.clone()))?;
            let reaped = CancellationToken::new();
            let completion = reaped.clone().drop_guard();
            let driver = tokio::spawn(async move {
                let _completion = completion;
                supervise(
                    child,
                    guard,
                    input,
                    stop,
                    request.signal,
                    request.policy.timeout,
                )
                .await
            });
            // A detached descendant can inherit either pipe. Give buffered
            // output one finite drain window, even if that holder keeps writing.
            let output = streams
                .take_until(async move {
                    reaped.cancelled().await;
                    tokio::time::sleep(request.policy.exit_stdio_grace).await;
                })
                .map(|bytes| bytes.into_event(true))
                .chain(stream::once(async move {
                    let result = driver
                        .await
                        .unwrap_or_else(|error| Err(ExecError::Backend(error.to_string())));
                    drop(owner);
                    ExecEvent::Exit(result)
                }));
            Ok(StdioRun {
                stdin,
                output: Box::pin(output),
            })
        })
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

fn missing_pipe() -> ExecError {
    ExecError::Backend("Missing process pipe".into())
}

async fn supervise(
    mut child: Child,
    mut guard: Option<KillGuard>,
    mut input: mpsc::Receiver<Bytes>,
    stop: CancellationToken,
    signal: CancellationToken,
    timeout: Option<Duration>,
) -> Result<ExecExit, ExecError> {
    let mut pipe = child.stdin.take().ok_or_else(missing_pipe)?;
    let interrupted = async {
        let Some(duration) = timeout else {
            signal.cancelled().await;
            return ExecError::Aborted;
        };
        tokio::select! {
            biased;
            () = signal.cancelled() => ExecError::Aborted,
            () = tokio::time::sleep(duration) => ExecError::TimedOut { timeout: duration, shell_exit: None },
        }
    };
    tokio::pin!(interrupted);
    let mut reason = tokio::select! {
        biased;
        error = &mut interrupted => Some(error),
        status = child.wait() => return finish(status, &mut guard),
        () = stop.cancelled() => None,
        error = async {
            while let Some(bytes) = input.recv().await {
                if let Err(error) = pipe.write_all(&bytes).await {
                    return Some(ExecError::StdinWrite(error.kind()));
                }
            }
            None
        } => error,
    };
    drop(pipe);
    drop(input);
    // EOF starts escalation but ends neither the request nor its deadline.
    let status = {
        let shutdown = reap(&mut child, guard.as_ref());
        tokio::pin!(shutdown);
        tokio::select! {
            biased;
            error = &mut interrupted, if reason.is_none() => {
                reason = Some(error);
                shutdown.await
            }
            status = &mut shutdown => status,
        }
    };
    let exit = finish(status, &mut guard)?;
    reason.map_or(Ok(exit), Err)
}

async fn reap(
    child: &mut Child,
    guard: Option<&KillGuard>,
) -> std::io::Result<std::process::ExitStatus> {
    let grace = Duration::from_secs(1);
    if let Ok(status) = tokio::time::timeout(grace, child.wait()).await {
        status
    } else {
        #[cfg(unix)]
        if let Some(pid) = child
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .and_then(rustix::process::Pid::from_raw)
        {
            let _sent = rustix::process::kill_process_group(pid, rustix::process::Signal::TERM);
        }
        if let Ok(status) = tokio::time::timeout(grace, child.wait()).await {
            status
        } else {
            if let Some(active) = guard {
                active.kill();
            }
            child.wait().await
        }
    }
}

fn finish(
    status: std::io::Result<std::process::ExitStatus>,
    guard: &mut Option<KillGuard>,
) -> Result<ExecExit, ExecError> {
    let status = status.map_err(|error| ExecError::Backend(error.to_string()))?;
    if let Some(active) = guard {
        active.reaped = true;
    }
    Ok(ExecExit::new(Some(exit_code(status))))
}

async fn prepare(
    request: &ExecRequest,
) -> Result<(super::ShellConfig, Cow<'_, str>, Cow<'_, str>), ExecError> {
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
    Ok(match &request.command {
        crate::exec::ExecCommand::Shell { shell, command } => {
            // Shell lookup uses synchronous `which`/`git` subprocesses upstream.
            // Running it in spawn_blocking keeps those short blocking calls off the
            // async worker while this future is being polled.
            let is_powershell = matches!(shell, Shell::PowerShell);
            let (resolved, name) = match shell {
                Shell::Bash { path } => {
                    let path = path.clone();
                    (
                        tokio::task::spawn_blocking(move || resolve_shell_config(path.as_deref()))
                            .await,
                        "bash",
                    )
                }
                Shell::PowerShell => {
                    let env = request.policy.env.clone();
                    (
                        tokio::task::spawn_blocking(move || resolve_powershell_config(&env)).await,
                        "PowerShell",
                    )
                }
            };
            let config = match resolved {
                Ok(Ok(config)) => config,
                Ok(Err(error)) => return Err(ExecError::Shell(error)),
                Err(error) => return Err(ExecError::Backend(error.to_string())),
            };
            let command = if is_powershell {
                Cow::Owned(crate::exec::shell::powershell_command(
                    &config.shell,
                    command,
                ))
            } else {
                Cow::Borrowed(command.as_str())
            };
            (config, command, Cow::Borrowed(name))
        }
        crate::exec::ExecCommand::Program { program, args } => (
            crate::exec::ShellConfig {
                shell: program.clone(),
                args: args.clone(),
                transport: CommandTransport::Argv,
            },
            Cow::Borrowed(""),
            program.to_string_lossy(),
        ),
    })
}

async fn launch(
    request: &ExecRequest,
    tracked: Arc<StdMutex<HashSet<u32>>>,
    interactive: bool,
) -> Result<(Option<KillGuard>, Child, Option<String>), ExecError> {
    let (config, command, shell_name) = prepare(request).await?;
    #[cfg(target_os = "macos")]
    let mut process = match &request.policy.sandbox {
        Some(policy) => super::macos::command(policy, &config.shell).await?,
        None => Command::new(&config.shell),
    };
    #[cfg(not(target_os = "macos"))]
    let mut process = Command::new(&config.shell);
    let cwd_text = request.policy.cwd.to_string_lossy();
    if crate::fs_access::access_exists(&cwd_text).await.is_err() {
        return Err(ExecError::WorkingDirectoryMissing {
            cwd: request.policy.cwd.clone(),
            shell_name: shell_name.into_owned(),
        });
    }
    process.args(&config.args);
    let transport = config.transport;
    if transport == CommandTransport::Argv
        && matches!(request.command, crate::ExecCommand::Shell { .. })
    {
        process.arg(&*command);
    }
    process.stdin(if interactive || transport == CommandTransport::Stdin {
        std::process::Stdio::piped()
    } else {
        std::process::Stdio::null()
    });
    process
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .current_dir(&request.policy.cwd);
    request.policy.env.apply(process.as_std_mut());
    if transport == CommandTransport::Env {
        process.env(crate::exec::shell::SHELL_COMMAND_ENV_VAR, &*command);
    }
    #[cfg(unix)]
    process.process_group(0);
    #[cfg(target_os = "macos")]
    let wrapped = request.policy.sandbox.is_some();
    let kill = request.policy.kill;
    let signal = request.signal.clone();
    let spawn = move || -> Result<_, ExecError> {
        if signal.is_cancelled() {
            return Err(ExecError::Aborted);
        }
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
        let guard = child.id().map(|pid| KillGuard::new(pid, kill, tracked));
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
    let (guard, child) = match request.policy.sandbox.clone() {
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
    let (guard, child) = spawn()?;
    let stdin_command = (transport == CommandTransport::Stdin).then(|| command.into_owned());
    Ok((guard, child, stdin_command))
}

async fn run_local(
    request: ExecRequest,
    sender: mpsc::UnboundedSender<PipeBytes>,
    tracked: Arc<StdMutex<HashSet<u32>>>,
) -> Result<ExecExit, ExecError> {
    let (mut guard, mut child, stdin_command) = launch(&request, tracked, false).await?;
    let mut streams = pipes(&mut child, None)?;
    let mut ended = false;
    let mut stdin_write = child
        .stdin
        .take()
        .zip(stdin_command)
        .map(|(mut pipe, command)| {
            Box::pin(async move {
                drop(pipe.write_all(command.as_bytes()).await);
            })
        });
    let mut wait = Box::pin(child.wait());

    let started = tokio::time::Instant::now();
    let mut status = None;
    let mut shell_exit_after = None::<Duration>;
    let mut cancelled = false;
    let mut timed_out = false;
    let mut idle: Option<Pin<Box<tokio::time::Sleep>>> = None;
    let timeout_duration = request.policy.timeout;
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
                if ended {
                    break;
                }
                idle = Some(Box::pin(tokio::time::sleep(exit_stdio_grace)));
            }
            event = streams.next(), if !ended => {
                if let Some(bytes) = event {
                    drop(sender.send(bytes));
                    if status.is_some() {
                        idle = Some(Box::pin(tokio::time::sleep(exit_stdio_grace)));
                    }
                } else {
                    ended = true;
                    if status.is_some() { break; }
                }
            }
            () = async {
                if let Some(write) = &mut stdin_write {
                    write.as_mut().await;
                } else {
                    std::future::pending::<()>().await;
                }
            }, if stdin_write.is_some() => {
                stdin_write = None;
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
