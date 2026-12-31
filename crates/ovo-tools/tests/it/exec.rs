// Ported from earendil-works/pi packages/coding-agent/test/shell-kill-process-tree.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/5208-late-bash-output.test.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/tools.test.ts (MIT).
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

/// Upper bound for the "wait until the event is observed" helpers. The loops
/// return as soon as the event happens, so this is only a hang guard: keeping
/// it generous makes them independent of host load.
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

/// parity: MCP-TRANSPORT
#[cfg(unix)]
#[tokio::test]
async fn mcp_stdio_policy() {
    let temp = tempfile::tempdir().expect("cwd");
    let executor = LocalExecutor::new();
    let mut policy = ExecPolicy::new(temp.path().to_owned());
    policy.env.set.push(("LABEL".into(), "echo".into()));
    let mut req = ExecRequest::new(
        ExecCommand::Program {
            program: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                "read line; echo $LABEL:$line; echo err >&2; touch ready; cat".into(),
            ],
        },
        policy,
        CancellationToken::new(),
    );
    let mut run = executor.open_stdio(req.clone()).await.expect("launch");
    run.stdin.send("one\n".into()).await.expect("write");
    drop(run.stdin);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    loop {
        match tokio::time::timeout(EVENT_TIMEOUT, run.output.next())
            .await
            .expect("shutdown")
        {
            Some(ExecEvent::Output(bytes)) => stdout.extend(bytes),
            Some(ExecEvent::Stderr(bytes)) => stderr.extend(bytes),
            Some(ExecEvent::Exit(Ok(status))) => {
                assert_eq!(status.code, Some(0));
                break;
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(stdout, b"echo:one\n");
    assert_eq!(stderr, b"err\n");
    assert!(temp.path().join("ready").exists());
    req.policy.sandbox = Some(ovo_tools::SandboxPolicy {
        writable_roots: vec!["/".into()],
        allow_network: false,
    });
    assert!(matches!(
        executor.open_stdio(req.clone()).await,
        Err(ExecError::SandboxUnavailable)
    ));
    req.policy.sandbox = None;
    req.command = ExecCommand::Program {
        program: "/bin/sh".into(),
        args: vec!["-c".into(), "trap 'echo term > terminated' TERM; echo $$ > parent; read line || touch eof; sleep 30 & echo $! > descendant; wait; while :; do sleep 30; done".into()],
    };
    let run = executor
        .open_stdio(req.clone())
        .await
        .expect("stubborn program");
    let parent = wait_for_file_pid(&temp.path().join("parent")).await;
    drop(run.stdin);
    let descendant = wait_for_file_pid(&temp.path().join("descendant")).await;
    let status = tokio::time::timeout(EVENT_TIMEOUT, drain(run.output))
        .await
        .expect("force cleanup")
        .expect("status");
    assert_eq!(status.code, Some(137));
    assert!(temp.path().join("eof").exists());
    assert!(temp.path().join("terminated").exists());
    assert!(!pid_alive(parent));
    wait_pid_gone(descendant).await;
    req.command = ExecCommand::Program {
        program: "/bin/sh".into(),
        args: vec!["-c".into(), "echo $$ > owned; cat".into()],
    };
    let run = executor.open_stdio(req.clone()).await.expect("owned");
    let owned = wait_for_file_pid(&temp.path().join("owned")).await;
    let retained = run.stdin.clone();
    drop(run);
    wait_pid_gone(owned).await;
    assert!(retained.is_closed());
    let cancelled = req.signal.child_token();
    let mut abort = req.clone();
    abort.signal = cancelled.clone();
    let run = executor.open_stdio(abort).await.expect("cancel");
    cancelled.cancel();
    assert!(matches!(drain(run.output).await, Err(ExecError::Aborted)));
    req.command = ExecCommand::Program {
        program: "touch unexpected".into(),
        args: vec![],
    };
    assert!(matches!(
        executor.open_stdio(req).await,
        Err(ExecError::Spawn { .. })
    ));
    assert!(!temp.path().join("unexpected").exists());
}

#[cfg(unix)]
#[tokio::test]
async fn mcp_stdio_after_eof() {
    let mut results = Vec::new();
    let timeout = Duration::from_millis(500);
    for cancel in [false, true] {
        let temp = tempfile::tempdir().expect("cwd");
        let signal = CancellationToken::new();
        let mut policy = ExecPolicy::new(temp.path().to_owned());
        policy.timeout = Some(timeout);
        let command = ExecCommand::Program {
            program: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                "read x || echo eof; while [ ! -f release ]; do sleep 0.01; done".into(),
            ],
        };
        let mut run = LocalExecutor::new()
            .open_stdio(ExecRequest::new(command, policy, signal.clone()))
            .await
            .expect("launch");
        drop(run.stdin);
        assert!(
            matches!(run.output.next().await, Some(ExecEvent::Output(bytes)) if bytes == "eof\n")
        );
        if cancel {
            signal.cancel();
        } else {
            tokio::time::pause();
            tokio::time::advance(timeout + Duration::from_millis(1)).await;
            tokio::time::resume();
        }
        std::fs::write(temp.path().join("release"), "").expect("release");
        results.push(drain(run.output).await);
    }
    assert!(
        matches!(results.as_slice(), [Err(ExecError::TimedOut { timeout: duration, .. }), Err(ExecError::Aborted)] if *duration == timeout),
        "{results:?}"
    );
}

#[tokio::test]
async fn sandbox_unavailable() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cwd = temp.path().canonicalize().expect("cwd");
    let marker = cwd.join("marker");
    let executor = LocalExecutor::new();
    let mut req = request("touch marker", cwd.clone(), CancellationToken::new(), None);
    req.policy.sandbox = Some(ovo_tools::SandboxPolicy::default());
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
    {
        req.command = ExecCommand::Shell {
            shell: Shell::PowerShell,
            command: "echo x > marker".into(),
        };
        assert_unavailable(executor.exec(req.clone())).await;
        req.command = ExecCommand::Shell {
            shell: Shell::Bash {
                path: Some(cwd.join("missing-shell")),
            },
            command: "touch marker".into(),
        };
        assert_unavailable(executor.exec(req.clone())).await;
        req.command = ExecCommand::Program {
            program: "touch".into(),
            args: vec!["marker".into()],
        };
        assert_unavailable(executor.exec(req.clone())).await;
    }
    #[cfg(any(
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
    ))]
    {
        let file = cwd.join("file");
        std::fs::write(&file, "").expect("file");
        let changed = cwd.join("changed");
        std::fs::create_dir(&changed).expect("root");
        let mut policy = ovo_tools::SandboxPolicy {
            writable_roots: vec![cwd.clone(), changed.canonicalize().expect("root")],
            ..Default::default()
        };
        std::fs::remove_dir(&changed).expect("remove");
        std::os::unix::fs::symlink(&cwd, &changed).expect("replace root");
        req.policy.sandbox = Some(policy.clone());
        assert_unavailable(executor.exec(req.clone())).await;
        for root in [
            PathBuf::from("/"),
            ".".into(),
            file,
            cwd.join("missing"),
            cwd.join("."),
        ] {
            policy.writable_roots = vec![root];
            req.policy.sandbox = Some(policy.clone());
            assert_unavailable(executor.exec(req.clone())).await;
        }
        req.policy.sandbox = Some(ovo_tools::SandboxPolicy::default());
        #[cfg(target_os = "macos")]
        {
            req.policy.env.set.push(("INVALID".into(), "\0".into()));
            assert_unavailable(executor.exec(req.clone())).await;
        }
        #[cfg(target_os = "linux")]
        {
            req.command = ExecCommand::Program {
                program: cwd.join("missing-program"),
                args: vec![],
            };
            assert!(matches!(
                drain(executor.exec(req.clone())).await,
                Err(ExecError::Spawn { .. })
            ));
        }
    }
    req.signal.cancel();
    assert!(matches!(
        drain(executor.exec(req)).await,
        Err(ExecError::Aborted)
    ));
    assert!(!marker.exists());
}

async fn assert_unavailable(mut run: ovo_tools::ExecRun) {
    let Some(ExecEvent::Exit(Err(error))) = run.next().await else {
        panic!("expected a terminal error");
    };
    assert!(matches!(error, ExecError::SandboxUnavailable));
    assert_eq!(
        error.to_string(),
        "Process sandbox unavailable. Command blocked."
    );
    assert!(run.next().await.is_none());
}

#[cfg(any(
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
))]
#[tokio::test(start_paused = true)]
async fn sandbox_tree_cleanup() {
    for action in ["cancel", "timeout", "drop", "kill_all"] {
        let temp = tempfile::tempdir().expect("tempdir");
        let dir = temp.path().canonicalize().expect("cwd");
        let token = CancellationToken::new();
        let mut req = request(
            &tree_command(&dir),
            dir.clone(),
            token.clone(),
            (action == "timeout").then_some(Duration::from_millis(200)),
        );
        req.policy.sandbox = Some(ovo_tools::SandboxPolicy {
            writable_roots: vec![dir.clone()],
            ..Default::default()
        });
        let executor = LocalExecutor::new();
        let mut run = executor.exec(req);
        let shell = drive_until_file_pid(&mut run, &dir.join("shell.pid")).await;
        let child = drive_until_file_pid(&mut run, &dir.join("child.pid")).await;
        match action {
            "cancel" => {
                token.cancel();
                assert!(matches!(drain(run).await, Err(ExecError::Aborted)));
            }
            "timeout" => assert!(matches!(drain(run).await, Err(ExecError::TimedOut { .. }))),
            "kill_all" => {
                executor.kill_all();
                assert_eq!(drain(run).await.expect("killed").code, Some(137));
            }
            _ => drop(run),
        }
        wait_pid_gone(shell).await;
        wait_pid_gone(child).await;
    }
}

#[tokio::test]
async fn inherit_env_respects_remove() {
    const REMOVED: &str = "OVO_TEST_REMOVED_VAR";
    const TEST: &str = "exec::inherit_env_respects_remove";
    let binary = std::env::current_exe().expect("test binary");
    if std::env::var_os("OVO_ENV_PROBE").is_some() {
        let value = std::env::var(REMOVED).unwrap_or_else(|_| "unset".into());
        let kept = std::env::var("OVO_TEST_KEPT_VAR").expect("kept");
        let path = std::env::var("PATH").expect("path");
        std::io::Write::write_all(
            &mut std::io::stdout(),
            format!("probe={value}|{kept}|{path}|").as_bytes(),
        )
        .expect("probe output");
        return;
    }
    // Seed a private parent environment without mutating parallel tests.
    if std::env::var("OVO_TEST_KEPT_VAR").as_deref() != Ok("kept") {
        for spelling in [REMOVED, "ovo_test_removed_var"] {
            let status = tokio::process::Command::new(&binary)
                .args(["--exact", TEST])
                .env_clear()
                .env(spelling, "stale")
                .env("OVO_TEST_KEPT_VAR", "kept")
                .env("PATH", "base")
                .status()
                .await
                .expect("isolated test");
            assert!(status.success());
        }
        return;
    }

    for remove in [false, true] {
        for override_values in [false, true] {
            let mut req = ExecRequest::new(
                ExecCommand::Program {
                    program: binary.clone(),
                    args: vec!["--exact".into(), TEST.into(), "--nocapture".into()],
                },
                ExecPolicy::new(std::env::temp_dir()),
                CancellationToken::new(),
            );
            req.policy.timeout = Some(EVENT_TIMEOUT);
            let env = &mut req.policy.env;
            env.path_prepend = Some("first".into());
            if remove {
                env.remove.push(REMOVED.into());
            }
            if override_values {
                env.set = vec![
                    (REMOVED.into(), "new".into()),
                    ("PATH".into(), "/last".into()),
                ];
            }
            env.set.push(("OVO_ENV_PROBE".into(), "1".into()));
            let (code, out, err) = capture(req).await;
            assert_eq!(code, 0, "{err}");
            let value = if override_values {
                "new"
            } else if remove || std::env::var_os(REMOVED).is_none() {
                "unset"
            } else {
                "stale"
            };
            let path = if override_values {
                "/last"
            } else if cfg!(windows) {
                "first;base"
            } else {
                "first:base"
            };
            assert!(
                out.contains(&format!("probe={value}|kept|{path}|")),
                "{out}"
            );
        }
    }
}

async fn capture(req: ExecRequest) -> (i32, String, String) {
    let mut run = LocalExecutor::new().exec(req);
    let mut out = Vec::new();
    let mut err = Vec::new();
    loop {
        match run.next().await.expect("terminal event") {
            ExecEvent::Output(bytes) => out.extend(bytes),
            ExecEvent::Stderr(bytes) => err.extend(bytes),
            ExecEvent::Exit(status) => {
                return (
                    status.expect("launch").code.expect("exit code"),
                    String::from_utf8(out).expect("stdout"),
                    String::from_utf8(err).expect("stderr"),
                );
            }
            other => panic!("unexpected event {other:?}"),
        }
    }
}

#[cfg(any(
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
))]
#[tokio::test]
async fn sandbox_process_boundaries() {
    use std::net::{TcpListener, TcpStream};
    if let Ok(addr) = std::env::var("OVO_TEST_SANDBOX_ADDR") {
        #[cfg(target_os = "linux")]
        std::os::unix::net::UnixStream::pair().expect("local socket pair");
        match TcpStream::connect_timeout(&addr.parse().expect("address"), Duration::from_secs(3)) {
            Ok(_) => println!("probe connected"),
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                println!("probe denied")
            }
            Err(error) => panic!("unexpected network error: {error}"),
        }
        return;
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let base = temp.path().canonicalize().expect("base");
    let cwd = base.join("root '\" () $");
    let sibling = base.join("root '\" () $-sibling");
    let scratch = base.join("tmp");
    std::fs::create_dir_all(cwd.join(".git/hooks")).expect("hooks");
    std::fs::create_dir(&scratch).expect("scratch");
    std::fs::create_dir(&sibling).expect("sibling");
    let sentinel = sibling.join("sentinel");
    std::os::unix::fs::symlink(&sibling, cwd.join("link")).expect("link");
    let policy = ovo_tools::SandboxPolicy {
        writable_roots: vec![cwd.clone(), scratch.clone()],
        ..Default::default()
    };
    let command = r#"set -e
cat "$OUTSIDE"
cat >.git/hooks/test <<'EOF'
$literal
EOF
mktemp "$TMPDIR/item.XXXXXX"
echo ok >/dev/null
echo redirected >/dev/stderr
"#;
    for direct in [false, true] {
        let invocation = |script: &str| {
            if direct {
                ExecCommand::Program {
                    program: "/bin/sh".into(),
                    args: vec!["-c".into(), script.into()],
                }
            } else {
                ExecCommand::Shell {
                    shell: Shell::Bash { path: None },
                    command: script.into(),
                }
            }
        };
        for enabled in [false, true] {
            let mut req = ExecRequest::new(
                invocation(command),
                ExecPolicy::new(cwd.clone()),
                CancellationToken::new(),
            );
            req.policy.timeout = Some(EVENT_TIMEOUT);
            req.policy.env.set = vec![
                ("TMPDIR".into(), scratch.display().to_string()),
                ("OUTSIDE".into(), sentinel.display().to_string()),
            ];
            req.policy.sandbox = enabled.then(|| policy.clone());
            std::fs::write(&sentinel, "original\n").expect("sentinel");
            let (code, out, err) = capture(req.clone()).await;
            assert_eq!(code, 0, "{out} {err}");
            assert!(out.contains("original\n"));
            assert!(out.contains(&format!("{}/item.", scratch.display())));
            assert!(if direct { &err } else { &out }.contains("redirected"));
            assert_eq!(
                std::fs::read_to_string(cwd.join(".git/hooks/test")).expect("hook"),
                "$literal\n"
            );
            std::fs::remove_file(cwd.join(".git/hooks/test")).expect("remove");
            #[cfg(target_os = "linux")]
            for change in [r#"truncate -s 0 "$OUTSIDE""#, r#"mv "$OUTSIDE" moved"#] {
                req.command = invocation(change);
                let (code, out, err) = capture(req.clone()).await;
                assert_eq!(code != 0, enabled, "{out} {err}");
                if enabled {
                    assert_eq!(
                        std::fs::read_to_string(&sentinel).expect("sentinel"),
                        "original\n"
                    );
                } else {
                    std::fs::write(&sentinel, "original\n").expect("restore");
                }
            }
            for write in [
                r#"sh -c 'echo changed > "$OUTSIDE"'"#,
                "sh -c 'echo changed > link/sentinel'",
            ] {
                req.command = invocation(write);
                let (code, out, err) = capture(req.clone()).await;
                assert_eq!(code != 0, enabled, "{out} {err}");
                if enabled {
                    assert!(!if direct { err } else { out }.is_empty());
                }
                assert_eq!(
                    std::fs::read_to_string(&sentinel).expect("sentinel"),
                    if enabled { "original\n" } else { "changed\n" }
                );
            }
        }
    }

    let mut req = request(
        "touch denied",
        cwd.clone(),
        CancellationToken::new(),
        Some(EVENT_TIMEOUT),
    );
    req.policy.sandbox = Some(ovo_tools::SandboxPolicy::default());
    assert_ne!(capture(req.clone()).await.0, 0);
    assert!(!cwd.join("denied").exists());

    let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
    let binary = std::env::current_exe().expect("test binary");
    req.policy.env.set = vec![
        (
            "OVO_TEST_SANDBOX_ADDR".into(),
            listener.local_addr().expect("address").to_string(),
        ),
        ("PROBE".into(), binary.display().to_string()),
    ];
    for allow_network in [false, true] {
        req.policy.sandbox = Some(ovo_tools::SandboxPolicy {
            allow_network,
            ..policy.clone()
        });
        for command in [
            ExecCommand::Program {
                program: binary.clone(),
                args: vec![
                    "--exact".into(),
                    "exec::sandbox_process_boundaries".into(),
                    "--nocapture".into(),
                ],
            },
            ExecCommand::Shell {
                shell: Shell::Bash { path: None },
                command:
                    r#""$PROBE" --exact exec::sandbox_process_boundaries --nocapture; exit $?"#
                        .into(),
            },
        ] {
            req.command = command;
            let (code, out, err) = capture(req.clone()).await;
            assert_eq!(code, 0, "{out} {err}");
            assert!(
                out.contains(if allow_network {
                    "probe connected"
                } else {
                    "probe denied"
                }),
                "{out} {err}"
            );
        }
    }
}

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
#[test]
fn sandbox_linux_setup_failure() {
    use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};

    for syscall in [libc::SYS_landlock_create_ruleset, libc::SYS_seccomp] {
        std::thread::spawn(move || {
            let filter: BpfProgram = SeccompFilter::new(
                [(syscall, vec![])].into(),
                SeccompAction::Allow,
                SeccompAction::Errno(libc::EPERM.cast_unsigned()),
                std::env::consts::ARCH.try_into().expect("native arch"),
            )
            .expect("filter")
            .try_into()
            .expect("BPF");
            seccompiler::apply_filter(&filter).expect("block sandbox setup");
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(async {
                    let temp = tempfile::tempdir().expect("tempdir");
                    let cwd = temp.path().canonicalize().expect("cwd");
                    let mut req =
                        request("touch marker", cwd.clone(), CancellationToken::new(), None);
                    req.policy.sandbox = Some(ovo_tools::SandboxPolicy {
                        writable_roots: vec![cwd.clone()],
                        ..Default::default()
                    });
                    let executor = LocalExecutor::new();
                    assert_unavailable(executor.exec(req.clone())).await;
                    req.command = ExecCommand::Program {
                        program: "touch".into(),
                        args: vec!["marker".into()],
                    };
                    assert_unavailable(executor.exec(req)).await;
                    assert!(!cwd.join("marker").exists());
                });
        })
        .join()
        .expect("setup failure");
    }
}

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
#[test]
fn sandbox_linux_isolation() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("runtime")
        .block_on(async {
            let temp = tempfile::tempdir().expect("tempdir");
            let base = temp.path().canonicalize().expect("base");
            let root = base.join("root");
            std::fs::create_dir(&root).expect("root");
            let executor = LocalExecutor::new();
            let mut policy = ExecPolicy::new(root.clone());
            policy.sandbox = Some(ovo_tools::SandboxPolicy {
                writable_roots: vec![root.clone()],
                ..Default::default()
            });
            let mut run = executor.exec(ExecRequest::new(
                ExecCommand::Program {
                    program: "/bin/sh".into(),
                    args: vec!["-c".into(), tree_command(&root)],
                },
                policy,
                CancellationToken::new(),
            ));

            // Hold the sole blocking worker at the cwd check, then flush that
            // check. The next poll dispatches the spawn. Leave its result
            // queued while both processes report their pids.
            let (release, barrier) = std::sync::mpsc::channel();
            let held = tokio::task::spawn_blocking(move || {
                barrier.recv_timeout(EVENT_TIMEOUT).expect("release")
            });
            assert!(futures::poll!(run.next()).is_pending());
            release.send(()).expect("release");
            held.await.expect("barrier");
            tokio::task::spawn_blocking(|| ())
                .await
                .expect("cwd checked");
            assert!(futures::poll!(run.next()).is_pending());
            let shell = wait_for_file_pid(&root.join("shell.pid")).await;
            let child = wait_for_file_pid(&root.join("child.pid")).await;

            std::fs::write(base.join("parent"), "ok").expect("parent writes");
            std::net::TcpListener::bind("127.0.0.1:0").expect("parent networking");
            let plain = request(
                "touch plain",
                base.clone(),
                CancellationToken::new(),
                Some(EVENT_TIMEOUT),
            );
            assert_eq!(
                drain(executor.exec(plain)).await.expect("plain").code,
                Some(0)
            );
            assert!(base.join("plain").exists());
            drop(run);
            wait_pid_gone(shell).await;
            wait_pid_gone(child).await;
        });
}

#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    let Some(pid) = rustix::process::Pid::from_raw(pid.cast_signed()) else {
        return false;
    };
    rustix::process::test_kill_process(pid).is_ok()
}

fn read_pid(path: &Path) -> Option<u32> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

async fn wait_for_file_pid(path: &Path) -> u32 {
    let start = Instant::now();
    loop {
        if let Some(pid) = read_pid(path) {
            return pid;
        }
        assert!(start.elapsed() < EVENT_TIMEOUT, "pid file appeared");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(unix)]
async fn wait_pid_gone(pid: u32) {
    let start = Instant::now();
    while pid_alive(pid) {
        assert!(start.elapsed() < EVENT_TIMEOUT, "pid {pid} is gone");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn wait_for_file_pid_driving<S>(path: &Path, stream: &mut S) -> u32
where
    S: futures::Stream + Unpin,
{
    let start = Instant::now();
    loop {
        if let Some(pid) = read_pid(path) {
            return pid;
        }
        assert!(start.elapsed() < EVENT_TIMEOUT, "pid file appeared");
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
    reason = "the sleep runs inside spawn_blocking, where an outstanding blocking task holds tokio's paused clock while an event is awaited"
)]
fn blocking_sleep(duration: Duration) {
    std::thread::sleep(duration);
}

fn blocking_poll<T>(mut ready: impl FnMut() -> Option<T>, description: &str) -> T {
    let started = Instant::now();
    loop {
        if let Some(value) = ready() {
            return value;
        }
        assert!(started.elapsed() < EVENT_TIMEOUT, "{description}");
        blocking_sleep(Duration::from_millis(10));
    }
}

fn wait_for_file_blocking(path: &Path) {
    let description = format!("file appeared: {}", path.display());
    blocking_poll(|| path.exists().then_some(()), &description);
}

fn wait_for_file_pid_blocking(path: &Path) -> u32 {
    let description = format!("pid file appeared: {}", path.display());
    blocking_poll(|| read_pid(path), &description)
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

async fn drive_until_file_pid<S>(stream: &mut S, path: &Path) -> u32
where
    S: futures::Stream + Unpin,
{
    let path = path.to_path_buf();
    drive_until_blocking(stream, move || wait_for_file_pid_blocking(&path)).await
}

/// parity: TOOLS-EXEC
#[cfg(unix)]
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
#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn timeout_kills_process_tree() {
    // Upstream: tools.test.ts timeout behaviour and shell-kill-process-tree.test.ts.
    // The paused clock cannot reach the deadline until both pids are observed,
    // so the kill cannot race the shell's start-up.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let command = tree_command(&dir);
    let (_executor, _token, mut run) = start_tree(&command, Some(Duration::from_millis(200))).await;
    let shell_pid = drive_until_file_pid(&mut run, &dir.join("shell.pid")).await;
    let child_pid = drive_until_file_pid(&mut run, &dir.join("child.pid")).await;
    let result = drain(run).await;
    assert!(matches!(result, Err(ExecError::TimedOut { .. })));
    wait_pid_gone(shell_pid).await;
    wait_pid_gone(child_pid).await;
}

/// parity: TOOLS-EXEC
#[cfg(unix)]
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
#[cfg(unix)]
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
        tokio::task::spawn_blocking(|| blocking_sleep(Duration::from_millis(300)))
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
#[tokio::test(start_paused = true)]
async fn timeout_reports_shell_exit_when_background_writer_remains() {
    // Upstream: suite/regressions/11613.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let executor = LocalExecutor::new();
    let mut spec = request(
        &format!(
            "(while kill -0 $$ 2>/dev/null; do sleep 0.01; done; touch {dir}/reaped; while true; do echo tick; sleep 0.01; done) & exit 0",
            dir = dir.display()
        ),
        std::env::temp_dir(),
        CancellationToken::new(),
        Some(Duration::from_millis(300)),
    );
    spec.policy.exit_stdio_grace = Duration::from_secs(30);
    let mut run = executor.exec(spec);

    // `reaped` appears only after the executor's wait observes the shell exit;
    // the blocking file wait holds the paused clock before the deadline.
    drive_until_file_exists(&mut run, &dir.join("reaped")).await;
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
        (shell.after_seconds - 0.0).abs() < f64::EPSILON,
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
async fn late_descendant_output_survives_the_shell_exit() {
    // Upstream: suite/regressions/5303 — output written after the shell exited
    // must not be truncated.
    //
    // The descendant synchronises on an observable event instead of a cadence
    // of sleeps: `kill -0 $$` inside the subshell tests the *shell's* pid, so
    // it spins until the shell has been reaped (which is exactly when the
    // executor arms the grace) and then writes its whole block without
    // sleeping. The grace therefore only has to outlast one handshake instead
    // of twenty ticks.
    let executor = LocalExecutor::new();
    let mut spec = request(
        "(while kill -0 $$ 2>/dev/null; do sleep 0.05; done; \
         i=0; while [ $i -lt 20 ]; do echo late-$i; i=$((i+1)); done) & echo early",
        std::env::temp_dir(),
        CancellationToken::new(),
        None,
    );
    spec.policy.exit_stdio_grace = Duration::from_secs(30);
    let mut run = executor.exec(spec);
    let mut output = Vec::new();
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
    assert!(text.contains("early"), "{text}");
    for index in 0..20 {
        assert!(
            text.contains(&format!("late-{index}\n")),
            "late-{index} missing: {text}"
        );
    }
}

/// parity: TOOLS-EXEC
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quiet_descendant_releases_the_run() {
    // Upstream: utils/child-process.ts — a quiet inherited handle must release
    // the run once the grace elapses instead of holding it for the lifetime of
    // the descendant.
    //
    // When the run returns, the descendant is still alive, so the grace
    // released the run and the descendant's own exit did not.
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = temp.path().to_path_buf();
    let executor = LocalExecutor::new();
    let spec = request(
        &format!(
            "sleep 1000 & echo $! > {}/child.pid; echo done",
            dir.display()
        ),
        dir.clone(),
        CancellationToken::new(),
        None,
    );
    let result = tokio::time::timeout(EVENT_TIMEOUT, drain(executor.exec(spec))).await;
    let exit = result.expect("the stdio grace released the run");
    assert_eq!(exit.expect("exit").code, Some(0));
    let child_pid = wait_for_file_pid(&dir.join("child.pid")).await;
    assert!(
        pid_alive(child_pid),
        "the run outlived the quiet descendant instead of being released by the grace"
    );
    let _killed = rustix::process::kill_process(
        rustix::process::Pid::from_raw(child_pid.cast_signed()).expect("pid"),
        rustix::process::Signal::KILL,
    );
    wait_pid_gone(child_pid).await;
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
#[cfg(unix)]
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
