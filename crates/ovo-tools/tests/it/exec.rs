//! Behaviour tests for local process execution.

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use ovo_agent::{AgentTool as _, ToolCallRequest};
use ovo_tools::{
    BashOptions, BashTool, ExecCommand, ExecError, ExecEvent, ExecPolicy, ExecRequest, Executor,
    LocalExecutor, Shell, ToolContext,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

/// Upper bound for blocking event waits. The loops return as soon as the event
/// happens, so this is only a hang guard: keeping it generous makes them
/// independent of host load.
const EVENT_TIMEOUT: Duration = Duration::from_secs(30);

fn request(
    command: &str,
    cwd: PathBuf,
    signal: CancellationToken,
    timeout: Option<Duration>,
) -> ExecRequest {
    let mut policy = ExecPolicy::new(cwd);
    policy.timeout = timeout;
    ExecRequest::new(
        ExecCommand::Shell {
            shell: Shell::Bash { path: None },
            command: command.to_owned(),
        },
        policy,
        signal,
    )
}

fn pid_alive(pid: u32) -> bool {
    let Some(pid) = rustix::process::Pid::from_raw(pid.cast_signed()) else {
        return false;
    };
    rustix::process::test_kill_process(pid).is_ok()
}

fn read_pid(path: &PathBuf) -> Option<u32> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

async fn wait_for_file_pid(path: &PathBuf) -> u32 {
    let start = Instant::now();
    loop {
        if let Some(pid) = read_pid(path) {
            return pid;
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "pid file appeared"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn wait_pid_gone(pid: u32) {
    let start = Instant::now();
    while pid_alive(pid) {
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "pid {pid} is gone"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn wait_for_file_pid_driving<S>(path: &PathBuf, stream: &mut S) -> u32
where
    S: futures::Stream + Unpin,
{
    let start = Instant::now();
    loop {
        if let Some(pid) = read_pid(path) {
            return pid;
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "pid file appeared"
        );
        futures::future::poll_fn(|context| {
            let _ = std::pin::Pin::new(&mut *stream).poll_next(context);
            std::task::Poll::Ready(())
        })
        .await;
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn tree_command(dir: &Path) -> String {
    format!(
        "echo $$ > {q}shell.pid; sh -c 'echo $$ > {q}child.pid; sleep 30' & sleep 30",
        q = format!("{}/", dir.display())
    )
}

async fn start_tree(
    command: &str,
    timeout: Option<Duration>,
) -> (LocalExecutor, CancellationToken, ovo_tools::ExecRun) {
    let executor = LocalExecutor::new();
    let token = CancellationToken::new();
    let run = executor.exec(request(
        command,
        std::env::temp_dir(),
        token.clone(),
        timeout,
    ));
    (executor, token, run)
}

async fn drain(mut run: ovo_tools::ExecRun) -> Result<ovo_tools::ExecExit, ExecError> {
    while let Some(event) = run.next().await {
        if let ExecEvent::Exit(result) = event {
            return result;
        }
    }
    panic!("exec stream ended without exit")
}

#[expect(
    clippy::disallowed_methods,
    reason = "the sleep runs inside spawn_blocking, where an outstanding blocking task holds tokio's paused clock while the file is awaited"
)]
fn wait_for_file_blocking(path: &Path) {
    let started = Instant::now();
    while !path.exists() {
        assert!(
            started.elapsed() < EVENT_TIMEOUT,
            "file appeared: {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

async fn drive_until_blocking<S, T, F>(stream: &mut S, wait: F) -> T
where
    S: futures::Stream + Unpin,
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let mut waiting = tokio::task::spawn_blocking(wait);
    futures::future::poll_fn(|context| {
        let _ = Pin::new(&mut *stream).poll_next(context);
        match std::future::Future::poll(Pin::new(&mut waiting), context) {
            Poll::Ready(joined) => Poll::Ready(joined.expect("blocking wait panicked")),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

async fn drive_until_file_exists<S>(stream: &mut S, path: &Path)
where
    S: futures::Stream + Unpin,
{
    let path = path.to_path_buf();
    drive_until_blocking(stream, move || wait_for_file_blocking(&path)).await;
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_kills_process_tree() {
    // Upstream: shell-kill-process-tree.test.ts.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let command = tree_command(&dir);
    let (_executor, token, mut run) = start_tree(&command, None).await;
    let shell_pid = wait_for_file_pid_driving(&dir.join("shell.pid"), &mut run).await;
    let child_pid = wait_for_file_pid_driving(&dir.join("child.pid"), &mut run).await;
    token.cancel();
    let result = drain(run).await;
    assert!(matches!(result, Err(ExecError::Aborted)));
    wait_pid_gone(shell_pid).await;
    wait_pid_gone(child_pid).await;
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn timeout_kills_process_tree() {
    // Upstream: tools.test.ts timeout behaviour and shell-kill-process-tree.test.ts.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let command = tree_command(&dir);
    let (_executor, _token, mut run) = start_tree(&command, Some(Duration::from_millis(200))).await;
    let shell_pid = wait_for_file_pid_driving(&dir.join("shell.pid"), &mut run).await;
    let child_pid = wait_for_file_pid_driving(&dir.join("child.pid"), &mut run).await;
    let result = drain(run).await;
    assert!(matches!(result, Err(ExecError::TimedOut { .. })));
    wait_pid_gone(shell_pid).await;
    wait_pid_gone(child_pid).await;
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_exec_run_kills_process_tree() {
    // Upstream: shell-kill-process-tree.test.ts.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let command = tree_command(&dir);
    let (_executor, _token, mut run) = start_tree(&command, None).await;
    let shell_pid = wait_for_file_pid_driving(&dir.join("shell.pid"), &mut run).await;
    let child_pid = wait_for_file_pid_driving(&dir.join("child.pid"), &mut run).await;
    drop(run);
    wait_pid_gone(shell_pid).await;
    wait_pid_gone(child_pid).await;
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_tool_run_kills_process_tree() {
    // Upstream: suite/regressions/5208-late-bash-output.test.ts lifecycle coverage.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let context = ToolContext::new(dir.clone(), Arc::new(LocalExecutor::new())).expect("context");
    let tool = BashTool::new(&context, BashOptions::default());
    let token = CancellationToken::new();
    let mut run = tool.execute(ToolCallRequest::new(
        "call".into(),
        json!({"command": tree_command(&dir)}),
        token,
    ));
    let shell_pid = wait_for_file_pid_driving(&dir.join("shell.pid"), &mut run).await;
    let child_pid = wait_for_file_pid_driving(&dir.join("child.pid"), &mut run).await;
    drop(run);
    wait_pid_gone(shell_pid).await;
    wait_pid_gone(child_pid).await;
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn partial_output_updates_are_throttled() {
    // Upstream: tools.test.ts should coalesce streaming updates for chatty output.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let context = ToolContext::new(dir, Arc::new(LocalExecutor::new())).expect("context");
    let tool = BashTool::new(&context, BashOptions::default());
    let mut run = tool.execute(ToolCallRequest::new(
        "call".into(),
        json!({"command": "i=0; while [ $i -lt 12 ]; do echo line-$i; sleep 0.05; i=$((i+1)); done"}),
        CancellationToken::new(),
    ));
    let mut updates = Vec::new();
    let mut final_text = None;
    while let Some(event) = run.next().await {
        match event {
            ovo_agent::ToolRunEvent::Update(update) => {
                let text = update
                    .content
                    .iter()
                    .find_map(|block| match block {
                        ovo_ai::types::content::UserContentBlock::Text(text) => {
                            Some(text.text.clone())
                        }
                        _ => None,
                    })
                    .unwrap_or_default();
                if !text.is_empty() {
                    updates.push((Instant::now(), text));
                }
            }
            ovo_agent::ToolRunEvent::Finished(Ok(result)) => {
                final_text = result.content.iter().find_map(|block| match block {
                    ovo_ai::types::content::UserContentBlock::Text(text) => Some(text.text.clone()),
                    _ => None,
                });
            }
            ovo_agent::ToolRunEvent::Finished(Err(error)) => panic!("tool failed: {error}"),
            _ => {}
        }
    }
    assert!(updates.len() >= 3, "updates: {}", updates.len());
    for pair in updates.windows(2).take(updates.len().saturating_sub(2)) {
        assert!(pair[1].0.duration_since(pair[0].0) >= Duration::from_millis(90));
    }
    assert_eq!(
        updates.last().map(|(_, text)| text.as_str()),
        final_text.as_deref()
    );
}

/// parity: TOOLS-EXEC
#[tokio::test(start_paused = true)]
async fn shell_exit_seen_after_the_deadline_is_not_reported() {
    for _ in 0..8 {
        let temp = tempfile::tempdir().expect("tempdir");
        let dir = temp.path().to_path_buf();
        let executor = LocalExecutor::new();
        let mut run = executor.exec(request(
            &format!(
                "sleep 1000 & touch {dir}/ready; while [ ! -e {dir}/go ]; do sleep 0.01; done; exit 0",
                dir = dir.display()
            ),
            std::env::temp_dir(),
            CancellationToken::new(),
            Some(Duration::from_millis(300)),
        ));

        // Synchronise on the shell having started its polling loop while a
        // blocking wait holds the paused clock before the deadline.
        drive_until_file_exists(&mut run, &dir.join("ready")).await;
        std::fs::write(dir.join("go"), b"").expect("go file");

        // Give the shell real time to observe `go` and exit while the run is
        // not polled; the outstanding blocking task still holds the paused clock.
        tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(300)))
            .await
            .expect("shell-exit wait panicked");
        tokio::time::advance(Duration::from_secs(1)).await;
        let result = drain(run).await;
        let Err(ExecError::TimedOut {
            shell_exit: None, ..
        }) = result
        else {
            panic!("expected timeout without a reported shell exit: {result:?}")
        };
    }
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn timeout_reports_shell_exit_when_background_writer_remains() {
    // Upstream: suite/regressions/11613.
    let executor = LocalExecutor::new();
    let token = CancellationToken::new();
    let run = executor.exec(request(
        "(while true; do echo tick; sleep 0.01; done) & exit 0",
        std::env::temp_dir(),
        token,
        Some(Duration::from_millis(300)),
    ));
    let result = drain(run).await;
    let Err(ExecError::TimedOut {
        shell_exit: Some(shell),
        ..
    }) = result
    else {
        panic!("expected shell-exit timeout: {result:?}")
    };
    assert_eq!(shell.exit_code, 0);
    assert!(
        shell.after_seconds <= 0.2,
        "after_seconds {}",
        shell.after_seconds
    );

    let executor = LocalExecutor::new();
    let run = executor.exec(request(
        "sleep 2",
        std::env::temp_dir(),
        CancellationToken::new(),
        Some(Duration::from_millis(200)),
    ));
    let result = drain(run).await;
    assert!(matches!(
        result,
        Err(ExecError::TimedOut {
            shell_exit: None,
            ..
        })
    ));
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn descendant_output_extends_idle_grace_but_quiet_descendant_releases() {
    // Upstream: suite/regressions/5303.
    let executor = LocalExecutor::new();
    // The descendant writes every 10 ms, well inside the 100 ms grace, so load on the test host
    // cannot open a gap that ends the run early.
    let run = executor.exec(request(
        "(i=0; while [ $i -lt 20 ]; do echo late-$i; i=$((i+1)); sleep 0.01; done) & echo early",
        std::env::temp_dir(),
        CancellationToken::new(),
        None,
    ));
    let mut output = Vec::new();
    let mut run = run;
    while let Some(event) = run.next().await {
        match event {
            ExecEvent::Output(bytes) => output.extend_from_slice(&bytes),
            ExecEvent::Exit(result) => {
                assert_eq!(result.expect("exit").code, Some(0));
                break;
            }
            _ => {}
        }
    }
    let text = String::from_utf8_lossy(&output);
    assert!(text.contains("early"));
    assert!(text.contains("late-0\n"), "{text}");
    assert!(text.contains("late-19\n"), "{text}");

    let start = Instant::now();
    let run = executor.exec(request(
        "(sleep 5) & echo done",
        std::env::temp_dir(),
        CancellationToken::new(),
        None,
    ));
    let result = drain(run).await;
    assert_eq!(result.expect("exit").code, Some(0));
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "elapsed {:?}",
        start.elapsed()
    );
}

fn fd_count() -> usize {
    std::fs::read_dir("/dev/fd")
        .or_else(|_| std::fs::read_dir("/proc/self/fd"))
        .map(std::iter::Iterator::count)
        .unwrap_or(0)
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn thousand_short_commands_do_not_leak_fds_or_output_files() {
    // Upstream: process lifecycle coverage in tools.test.ts; fd assertion is ovo-specific.
    let temp = tempfile::tempdir().expect("tempdir");
    let baseline = fd_count();
    let executor = LocalExecutor::new();
    for _ in 0..1000 {
        let run = executor.exec(request(
            "true",
            temp.path().to_path_buf(),
            CancellationToken::new(),
            None,
        ));
        assert_eq!(drain(run).await.expect("exit").code, Some(0));
    }
    let after = fd_count();
    assert!(
        after <= baseline + 8,
        "fds baseline {baseline}, after {after}"
    );
    assert!(
        !std::fs::read_dir(temp.path())
            .expect("readdir")
            .any(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .starts_with("pi-bash-")
            })
    );
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signal_exits_map_to_128_plus_signal() {
    // Upstream: tools.test.ts should map signal-killed commands to 128 plus the signal number.
    for (command, code) in [
        ("printf 'before\\n'; kill -KILL $$", 137),
        ("printf 'before\\n'; kill -TERM $$", 143),
    ] {
        let executor = LocalExecutor::new();
        let run = executor.exec(request(
            command,
            std::env::temp_dir(),
            CancellationToken::new(),
            None,
        ));
        assert_eq!(drain(run).await.expect("exit").code, Some(code));
    }
}

/// parity: TOOLS-EXEC
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kill_all_kills_running_tree() {
    // Upstream: shell.ts killTrackedDetachedChildren callers.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let command = tree_command(&dir);
    let (executor, _token, mut run) = start_tree(&command, None).await;
    let shell_pid = wait_for_file_pid_driving(&dir.join("shell.pid"), &mut run).await;
    let child_pid = wait_for_file_pid_driving(&dir.join("child.pid"), &mut run).await;
    executor.kill_all();
    let result = drain(run).await;
    wait_pid_gone(shell_pid).await;
    wait_pid_gone(child_pid).await;
    assert!(result.is_ok() || matches!(result, Err(ExecError::Aborted)));
}
