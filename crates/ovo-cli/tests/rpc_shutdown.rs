//! RPC subprocess and controlled shutdown orders.
#![cfg(unix)]
mod common;

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        reason = "unexpected subprocess events or server diagnostics fail the test"
    )]
    use std::ops::ControlFlow;
    use std::process::Stdio;
    use std::sync::Arc;
    use std::time::Duration;

    use futures::{FutureExt as _, StreamExt as _};
    use ovo_rpc::rpc::{ShutdownSignal, run_rpc_mode};
    use ovo_tools::{
        ExecCommand, ExecEvent, ExecPolicy, ExecRequest, Executor as _, LocalExecutor, Shell,
    };
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::process::{Child, Command};
    use tokio::sync::oneshot;

    use super::common;

    const TIMEOUT: Duration = Duration::from_secs(30);

    /// parity: RPC-SHUTDOWN
    #[tokio::test]
    async fn shutdown_matches_pi() {
        use First::{Eof, Serving, Starting};
        use ShutdownSignal::{Hup, Term};
        startup(None, Handoff::Failure, 1).await;
        for (first, code) in [("-HUP", 129), ("-TERM", 143)] {
            startup(Some(first), Handoff::Failure, code).await;
            startup(Some(first), Handoff::Success, code).await;
        }
        for (first, later, code, flushes) in [
            (Eof, &[][..], 0, 1),
            (Eof, &[Term], 0, 1),
            (Eof, &[Hup], 0, 1),
            (Eof, &[Hup, Term], 143, 0),
            (Starting(Term), &[], 143, 0),
            (Starting(Hup), &[], 129, 1),
            (Serving(Term), &[], 143, 0),
            (Serving(Hup), &[], 129, 1),
            (Serving(Hup), &[Term], 143, 0),
            (Serving(Term), &[Hup], 129, 0),
        ] {
            tokio::time::timeout(TIMEOUT, controlled_order(first, later, code, flushes))
                .await
                .expect("shutdown hung");
        }
        for (trigger, code) in [
            (Trigger::Eof, 0),
            (Trigger::Signal("-TERM"), 143),
            (Trigger::Signal("-HUP"), 129),
            (Trigger::BrokenPipe, 1),
        ] {
            tokio::time::timeout(TIMEOUT, subprocess(trigger, code))
                .await
                .expect("RPC hung");
        }
    }

    enum Trigger {
        Eof,
        Signal(&'static str),
        BrokenPipe,
    }

    const SCRIPT: &str = r#"{"models":[{"id":"faux-1"}],"responses":[]}"#;

    fn rpc_command(dir: &std::path::Path) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
        command
            .args(["--mode", "rpc", "--model", "faux/faux-1", "--no-session"])
            .env_clear()
            .env("HOME", dir)
            .env("OVO_TEST_FAUX_SCRIPT", dir.join("script.json"))
            .env("OVO_TEST_RPC_SIGNALS", "1")
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        command
    }

    async fn signal(pid: u32, name: &str) {
        assert!(
            Command::new("kill")
                .arg(name)
                .arg(pid.to_string())
                .kill_on_drop(true)
                .status()
                .await
                .expect("kill")
                .success()
        );
    }

    #[tokio::test]
    async fn repeated_signals_during_startup() {
        for (first, second, code) in [("-TERM", "-HUP", 129), ("-HUP", "-TERM", 143)] {
            startup(Some(first), Handoff::Repeat(second), code).await;
            startup(Some(first), Handoff::Helper(second), code).await;
        }
    }

    #[tokio::test]
    async fn list_models_respects_startup_shutdown() {
        for (first, code) in [(None, 0), (Some("-TERM"), 143), (Some("-HUP"), 129)] {
            startup(first, Handoff::List, code).await;
        }
    }

    enum Handoff {
        Repeat(&'static str),
        Helper(&'static str),
        List,
        Success,
        Failure,
    }

    async fn open_script(
        path: &std::path::Path,
        child: &mut Child,
    ) -> tokio::net::unix::pipe::Sender {
        // The FIFO accepts a writer only after the host opens its script.
        let pipe = tokio::net::unix::pipe::OpenOptions::new();
        loop {
            let error = match pipe.open_sender(path) {
                Ok(writer) => return writer,
                Err(error) => error,
            };
            assert!(
                child.try_wait().expect("status").is_none(),
                "host exited before opening script: {error}"
            );
            tokio::task::yield_now().await;
        }
    }

    async fn make_fifo(path: &std::path::Path) {
        assert!(
            Command::new("mkfifo")
                .arg(path)
                .kill_on_drop(true)
                .status()
                .await
                .expect("mkfifo")
                .success()
        );
    }

    async fn startup(first: Option<&str>, handoff: Handoff, code: i32) {
        let dir = tempfile::tempdir().expect("temp");
        let mut command = rpc_command(dir.path());
        if matches!(handoff, Handoff::List) {
            command.arg("--list-models");
        }
        let path = if matches!(handoff, Handoff::Helper(_)) {
            std::fs::write(dir.path().join("script.json"), SCRIPT).expect("script");
            let agent = dir.path().join("agent");
            std::fs::create_dir(&agent).expect("agent");
            command.env("OVO_CODING_AGENT_DIR", &agent);
            std::fs::write(
                agent.join("auth.json"),
                r#"{"faux":{"type":"api_key","key":"!echo $$ > helper.pid; (read line < gate) & wait"}}"#,
            )
            .expect("auth");
            // Killing the helper frees discovery. Keep the result from winning
            // the handoff between the two signals.
            command.env("OVO_TEST_RPC_HOLD_HANDOFF", "1");
            dir.path().join("gate")
        } else {
            dir.path().join("script.json")
        };
        make_fifo(&path).await;
        let mut child = command.spawn().expect("ovo");
        let pid = child.id().expect("running");
        let mut input = child.stdin.take().expect("stdin");
        let mut errors = BufReader::new(child.stderr.take().expect("stderr")).lines();
        let mut stdout = child.stdout.take().expect("stdout");
        let run = async {
            let mut script = open_script(&path, &mut child).await;
            input
                .write_all(b"{\"type\":\"get_state\"}\n")
                .await
                .expect("write");
            if let Some(first) = first {
                signal(pid, first).await;
                let line = errors
                    .next_line()
                    .await
                    .expect("read")
                    .expect("first signal");
                assert_eq!(format!("-{}", line.to_uppercase()), first);
            }
            match handoff {
                Handoff::Repeat(second) => signal(pid, second).await,
                Handoff::Helper(second) => {
                    let group = std::fs::read_to_string(dir.path().join("helper.pid"))
                        .expect("helper")
                        .trim()
                        .parse()
                        .expect("pid");
                    check_group(group).await;
                    signal(pid, second).await;
                }
                Handoff::Success | Handoff::List => {
                    script.write_all(SCRIPT.as_bytes()).await.expect("release");
                    drop(script);
                }
                Handoff::Failure => drop(script),
            }
            let status = child.wait().await.expect("exit");
            if matches!(handoff, Handoff::List) && first.is_none() {
                let mut text = String::new();
                stdout.read_to_string(&mut text).await.expect("listing");
                assert_eq!(
                    text,
                    concat!(
                        "provider  model   context  max-out  thinking  images\n",
                        "faux      faux-1  128K     16.4K    no        yes   \n"
                    )
                );
            } else {
                assert_eq!(stdout.read(&mut [0]).await.expect("stdout"), 0);
            }
            status
        };
        let status = tokio::time::timeout(TIMEOUT, run).await;
        if status.is_err() {
            child.kill().await.expect("reap stalled host");
        }
        assert_eq!(status.expect("startup shutdown hung").code(), Some(code));
        check_group(pid.into()).await;
    }

    async fn subprocess(trigger: Trigger, code: i32) {
        let dir = tempfile::tempdir().expect("temp");
        std::fs::write(dir.path().join("script.json"), SCRIPT).expect("script");
        let mut child = rpc_command(dir.path()).spawn().expect("ovo");
        let pid = child.id().expect("running");
        let mut input = child.stdin.take().expect("stdin");
        let mut lines = BufReader::new(child.stdout.take().expect("stdout")).lines();
        input
            .write_all(b"{\"type\":\"get_state\"}\n")
            .await
            .expect("write");
        let line = lines.next_line().await.expect("read").expect("ready");
        let response: serde_json::Value = serde_json::from_str(&line).expect("state");
        assert_eq!(
            response.get("command").and_then(serde_json::Value::as_str),
            Some("get_state")
        );
        match trigger {
            Trigger::BrokenPipe => {
                drop(lines);
                input
                    .write_all(b"{}\n")
                    .await
                    .expect("write to closed output");
            }
            Trigger::Signal(name) => signal(pid, name).await,
            Trigger::Eof => drop(input),
        }
        assert_eq!(child.wait().await.expect("exit").code(), Some(code));

        check_group(pid.into()).await;
    }

    struct Output {
        flushes: usize,
        done: Option<oneshot::Sender<usize>>,
    }

    impl std::io::Write for Output {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }

    impl Drop for Output {
        fn drop(&mut self) {
            self.done
                .take()
                .expect("sender")
                .send(self.flushes)
                .expect("report");
        }
    }

    async fn tracked_child(
        executor: &LocalExecutor,
        cwd: std::path::PathBuf,
    ) -> (ovo_tools::ExecRun, i64) {
        let mut child = executor.exec(ExecRequest::new(
            ExecCommand::Shell {
                shell: Shell::Bash { path: None },
                command: "echo $$; exec sleep 60".into(),
            },
            ExecPolicy::new(cwd),
            tokio_util::sync::CancellationToken::new(),
        ));
        let Some(ExecEvent::Output(pid)) = child.next().await else {
            panic!("no shell")
        };
        let group = std::str::from_utf8(&pid)
            .expect("pid")
            .trim()
            .parse()
            .expect("group");
        (child, group)
    }

    async fn check_child(mut child: ovo_tools::ExecRun, group: i64) {
        assert!(
            matches!(child.next().await, Some(ExecEvent::Exit(Ok(exit))) if exit.code == Some(137))
        );
        check_group(group).await;
    }

    async fn check_group(group: i64) {
        assert_eq!(
            tokio::task::spawn_blocking(move || common::live_group_members(group))
                .await
                .expect("ps"),
            Vec::<String>::new()
        );
    }

    enum First {
        Starting(ShutdownSignal),
        Serving(ShutdownSignal),
        Eof,
    }

    async fn controlled_order(first: First, later: &[ShutdownSignal], code: u8, flushes: usize) {
        let dir = tempfile::tempdir().expect("temp");
        let cwd = dir.path().to_path_buf();
        let mut options = ovo_host::HostOptions::new(
            cwd.clone(),
            ovo_config::AgentDir::new(cwd.join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");

        // Hold a real writer read across disposal, so that every trigger is ordered.
        let session = Arc::clone(runtime.session());
        let (release, read) = common::block_writer(Arc::clone(&session)).await;
        let (mut send, signals) = futures::channel::mpsc::channel(2);
        let (done, output) = oneshot::channel();
        let (client, input) = tokio::io::duplex(32);
        let (ready, startup) = oneshot::channel();
        let mut server = std::pin::pin!(run_rpc_mode(
            async { ControlFlow::<(), _>::Continue(startup.await.expect("ready")) },
            Arc::clone(&executor),
            tokio::runtime::Handle::current(),
            input,
            Box::new(Output {
                flushes: 0,
                done: Some(done)
            }),
            signals,
            |error| panic!("{error}")
        ));
        let mut pending = || assert_eq!(server.as_mut().now_or_never(), None);
        pending();
        if let First::Starting(signal) = first {
            let (child, group) = tracked_child(&executor, cwd.clone()).await;
            send.try_send(signal).expect("startup signal");
            pending();
            check_child(child, group).await;
        }
        ready.send(runtime).expect("handoff");
        pending();
        if let First::Serving(signal) = first {
            send.try_send(signal).expect("first");
            pending();
        }
        drop(client);
        pending();

        // A child started while disposal is pending must be caught by the next
        // signal or the final sweep after the last await.
        let (child, group) = tracked_child(&executor, cwd).await;
        for &signal in later {
            send.try_send(signal).expect("later");
        }
        if later.len() + usize::from(!matches!(first, First::Eof)) == 2 {
            assert_eq!(
                server.as_mut().now_or_never(),
                Some(ControlFlow::Continue(code))
            );
            release.send(()).expect("release");
        } else {
            pending();
            release.send(()).expect("release");
            assert_eq!(server.await, ControlFlow::Continue(code));
            assert!(session.read_session(|_| ()).await.is_err());
        }
        read.await.expect("join");
        assert_eq!(output.await.expect("writer closed"), flushes);
        check_child(child, group).await;
    }
}
