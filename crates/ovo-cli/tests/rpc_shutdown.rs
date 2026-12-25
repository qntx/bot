//! RPC subprocess and controlled shutdown orders.
#![cfg(unix)]
mod common;

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        reason = "unexpected subprocess events or server diagnostics fail the test"
    )]
    use std::process::Stdio;
    use std::sync::Arc;
    use std::time::Duration;

    use futures::{FutureExt as _, StreamExt as _};
    use ovo_rpc::rpc::{ShutdownSignal, run_rpc_mode};
    use ovo_tools::{
        ExecCommand, ExecEvent, ExecPolicy, ExecRequest, Executor as _, LocalExecutor, Shell,
    };
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::process::Command;
    use tokio::sync::oneshot;

    use super::common;

    const TIMEOUT: Duration = Duration::from_secs(30);

    /// parity: RPC-SHUTDOWN
    #[tokio::test]
    async fn shutdown_matches_pi() {
        use ShutdownSignal::{Hup, Term};
        for (first, later, code, flushes) in [
            (None, &[][..], 0, 1),
            (None, &[Term], 0, 1),
            (None, &[Hup], 0, 1),
            (Some(Term), &[], 143, 0),
            (Some(Hup), &[], 129, 1),
            (Some(Hup), &[Term], 143, 0),
            (Some(Term), &[Hup], 129, 0),
            (None, &[Hup, Term], 143, 0),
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

    async fn subprocess(trigger: Trigger, code: i32) {
        let dir = tempfile::tempdir().expect("temp");
        let script = dir.path().join("script.json");
        std::fs::write(&script, r#"{"models":[{"id":"faux-1"}],"responses":[]}"#).expect("script");
        let mut child = Command::new(env!("CARGO_BIN_EXE_ovo"))
            .args(["--mode", "rpc", "--model", "faux/faux-1", "--no-session"])
            .env_clear()
            .env("HOME", dir.path())
            .env("OVO_TEST_FAUX_SCRIPT", script)
            .current_dir(dir.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .expect("ovo");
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
            Trigger::Signal(name) => {
                assert!(
                    Command::new("kill")
                        .arg(name)
                        .arg(pid.to_string())
                        .status()
                        .await
                        .expect("kill")
                        .success()
                );
            }
            Trigger::Eof => drop(input),
        }
        assert_eq!(child.wait().await.expect("exit").code(), Some(code));

        assert_eq!(
            tokio::task::spawn_blocking(move || common::live_group_members(i64::from(pid)))
                .await
                .expect("ps"),
            Vec::<String>::new()
        );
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

    async fn block_writer(
        reader: Arc<ovo_harness::AgentSession>,
    ) -> (std::sync::mpsc::Sender<()>, tokio::task::JoinHandle<()>) {
        let (entered, blocked) = oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let read = tokio::spawn(async move {
            reader
                .read_session(move |_| {
                    entered.send(()).expect("ready");
                    wait.recv_timeout(TIMEOUT).expect("release");
                })
                .await
                .expect("read");
        });
        blocked.await.expect("blocked");
        (release, read)
    }

    async fn check_child(mut child: ovo_tools::ExecRun, group: i64) {
        assert!(
            matches!(child.next().await, Some(ExecEvent::Exit(Ok(exit))) if exit.code == Some(137))
        );
        assert_eq!(
            tokio::task::spawn_blocking(move || common::live_group_members(group))
                .await
                .expect("ps"),
            Vec::<String>::new()
        );
    }

    async fn controlled_order(
        first: Option<ShutdownSignal>,
        later: &[ShutdownSignal],
        code: u8,
        flushes: usize,
    ) {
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
        let (release, read) = block_writer(Arc::clone(&session)).await;
        let (mut send, signals) = futures::channel::mpsc::channel(2);
        let (done, output) = oneshot::channel();
        let (client, input) = tokio::io::duplex(32);
        let mut server = std::pin::pin!(run_rpc_mode(
            runtime,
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
        if let Some(signal) = first {
            send.try_send(signal).expect("first");
            assert_eq!(server.as_mut().now_or_never(), None);
        }
        drop(client);
        assert_eq!(server.as_mut().now_or_never(), None);

        // A child started while disposal is pending must be caught by the next
        // signal or the final sweep after the last await.
        let (child, group) = tracked_child(&executor, cwd).await;
        for &signal in later {
            send.try_send(signal).expect("later");
        }
        if later.len() + usize::from(first.is_some()) == 2 {
            assert_eq!(server.as_mut().now_or_never(), Some(code));
            release.send(()).expect("release");
        } else {
            assert_eq!(server.as_mut().now_or_never(), None);
            release.send(()).expect("release");
            assert_eq!(server.await, code);
            assert!(session.read_session(|_| ()).await.is_err());
        }
        read.await.expect("join");
        assert_eq!(output.await.expect("writer closed"), flushes);
        check_child(child, group).await;
    }
}
