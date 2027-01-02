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
    use ovo_rpc::rpc::{ShutdownSignal, Startup, run_rpc_mode};
    use ovo_tools::{
        ExecCommand, ExecEvent, ExecPolicy, ExecRequest, Executor as _, LocalExecutor, Shell,
    };
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::process::{Child, Command};
    use tokio::sync::oneshot;

    use super::common;

    const TIMEOUT: Duration = Duration::from_secs(30);

    /// parity: RPC-COMMANDS
    /// parity: RPC-SHUTDOWN
    #[tokio::test]
    async fn shutdown_matches_pi() {
        use First::{Eof, Serving, Starting};
        use ShutdownSignal::{Hup, Term};
        signal_at_handoff(|| Startup::Failure).await;
        startup(None, Handoff::Failure, 1).await;
        tokio::time::timeout(TIMEOUT, broken_listing())
            .await
            .expect("broken listing hung");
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
            (Starting(Hup), &[], 129, 0),
            (Serving(Term), &[], 143, 0),
            (Serving(Hup), &[], 129, 1),
            (Serving(Hup), &[Term], 143, 0),
            (Serving(Term), &[Hup], 129, 0),
        ] {
            Box::pin(tokio::time::timeout(
                TIMEOUT,
                controlled_order(first, later, code, flushes),
            ))
            .await
            .expect("shutdown hung");
        }
        for (trigger, code) in [
            (Trigger::AbortBash, 0),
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
        AbortBash,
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

    async fn acknowledge(child: &mut Child, first: &str) {
        signal(child.id().expect("running"), first).await;
        let mut errors = BufReader::new(child.stderr.as_mut().expect("stderr")).lines();
        let line = tokio::time::timeout(Duration::from_secs(5), errors.next_line())
            .await
            .expect("signal ignored")
            .expect("read")
            .expect("first signal");
        assert_eq!(format!("-{}", line.to_uppercase()), first);
    }

    #[tokio::test]
    async fn repeated_signals_during_startup() {
        tokio::time::timeout(TIMEOUT, async {
            let (mut child, fixture, _, waiting) = start_helpers().await;
            child.kill().await.expect("interrupted fixture");
            drop(fixture);
            await_group_exit(waiting).await;
        })
        .await
        .expect("fixture cleanup hung");
        for (first, second, code) in [("-TERM", "-HUP", 129), ("-HUP", "-TERM", 143)] {
            startup(Some(first), Handoff::Repeat(second), code).await;
            tokio::time::timeout(TIMEOUT, helpers(first, second, code))
                .await
                .expect("helper shutdown hung");
        }
    }

    #[tokio::test]
    async fn list_models_respects_startup_shutdown() {
        signal_at_handoff(|| Startup::Listing("late".into())).await;
        for (first, code) in [(None, 0), (Some("-TERM"), 143), (Some("-HUP"), 129)] {
            startup(first, Handoff::List, code).await;
        }
        for (first, second, code) in [
            ("-TERM", Some("-HUP"), 129),
            ("-HUP", Some("-TERM"), 143),
            ("-TERM", None, 143),
            ("-HUP", None, 129),
        ] {
            tokio::time::timeout(TIMEOUT, stalled_listing(first, second, code))
                .await
                .expect("stalled listing did not exit");
        }
    }

    async fn signal_at_handoff(result: fn() -> Startup) {
        use ShutdownSignal::{Hup, Term};

        for (signal, expected) in [(Hup, 129), (Term, 143)] {
            let (mut send, signals) = futures::channel::mpsc::channel(2);
            let during_poll = async move {
                send.try_send(signal).expect("signal");
                result()
            };
            check_handoff(during_poll, signals, expected).await;
            check_handoff(
                std::future::ready(result()),
                futures::stream::iter([signal]),
                expected,
            )
            .await;
        }
    }

    // A handoff that resolves into failure or an already-queued signal
    // produces no output, so the loop never spawns its stdout writer and
    // nothing is ever flushed.
    async fn check_handoff(
        startup: impl Future<Output = Startup>,
        signals: impl futures::Stream<Item = ShutdownSignal> + Unpin,
        expected: u8,
    ) {
        // Any attempted write fails.
        let (done, output) = oneshot::channel();
        let server = Box::pin(run_rpc_mode(
            |_| startup,
            Arc::new(LocalExecutor::new()),
            tokio::runtime::Handle::current(),
            tokio::io::empty(),
            Box::new(Output {
                flushes: 0,
                done: Some(done),
            }),
            signals,
            |error| panic!("{error}"),
        ));
        let (code, count) = tokio::time::timeout(TIMEOUT, async { tokio::join!(server, output) })
            .await
            .expect("handoff stalled");
        assert_eq!(code, expected);
        assert_eq!(count.expect("flushes"), 0);
    }

    async fn broken_listing() {
        let dir = tempfile::tempdir().expect("temp");
        let fifo = dir.path().join("script.json");
        make_fifo(&fifo).await;
        let mut child = rpc_command(dir.path())
            .arg("--list-models")
            .spawn()
            .expect("ovo");
        let mut script = open_script(&fifo, &mut child).await;
        drop(child.stdout.take().expect("stdout"));
        script.write_all(SCRIPT.as_bytes()).await.expect("script");
        drop(script);
        let output = child.wait_with_output().await.expect("exit");
        assert_eq!(output.status.code(), Some(1));
        let error = String::from_utf8(output.stderr).expect("diagnostic");
        assert_eq!(error.lines().count(), 1);
        assert!(error.starts_with("stdout write failed: "), "{error}");
    }

    async fn stalled_listing(first: &str, second: Option<&str>, code: i32) {
        use std::fmt::Write as _;
        let dir = tempfile::tempdir().expect("temp");
        let mut models = String::from(r#"{"models":[{"id":"faux-1"}"#);
        let mut expected = String::from(concat!(
            "provider  model      context  max-out  thinking  images\n",
            "faux      faux-1     128K     16.4K    no        yes   \n"
        ));
        for n in 2000..5000 {
            write!(models, r#",{{"id":"faux-{n}"}}"#).expect("model");
            writeln!(
                expected,
                "faux      faux-{n}  128K     16.4K    no        yes   "
            )
            .expect("row");
        }
        models.push_str(r#"],"responses":[]}"#);
        std::fs::write(dir.path().join("script.json"), models).expect("script");
        let mut child = rpc_command(dir.path())
            .arg("--list-models")
            .spawn()
            .expect("ovo");
        let pid = child.id().expect("running");
        let mut stdout = child.stdout.take().expect("stdout");
        let mut bytes = vec![0; 8];
        stdout.read_exact(&mut bytes).await.expect("header");
        assert_eq!(bytes, b"provider");
        acknowledge(&mut child, first).await;
        if let Some(second) = second {
            signal(pid, second).await;
            assert_eq!(child.wait().await.expect("forced exit").code(), Some(code));
        }
        stdout.read_to_end(&mut bytes).await.expect("listing");
        assert_eq!(child.wait().await.expect("exit").code(), Some(code));
        if second.is_some() {
            assert!(bytes.len() < expected.len());
            assert!(expected.as_bytes().starts_with(&bytes));
        } else {
            assert!(
                bytes == expected.as_bytes(),
                "incorrect listing ({} bytes)",
                bytes.len()
            );
        }
    }

    struct HelperFixture {
        dir: tempfile::TempDir,
        _reader: std::fs::File,
        _gate: std::fs::File,
    }

    async fn hold_fifo(path: &std::path::Path) -> std::fs::File {
        make_fifo(path).await;
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .expect("hold FIFO")
    }

    async fn ready_group(path: &std::path::Path, child: &mut Child) -> i64 {
        while !path.exists() {
            assert!(
                child.try_wait().expect("status").is_none(),
                "host exited before helper"
            );
            tokio::task::yield_now().await;
        }
        let report = std::fs::read_to_string(path).expect("helper");
        let (leader, reader) = report.trim().split_once(' ').expect("leader and reader");
        let group = leader.parse().expect("group");
        let members = group_members(group).await;
        for id in [leader, reader] {
            assert!(
                members
                    .iter()
                    .any(|line| line.split_whitespace().next() == Some(id))
            );
        }
        group
    }

    async fn start_helpers() -> (Child, HelperFixture, i64, i64) {
        let dir = tempfile::tempdir().expect("temp");
        // Open every gate before spawn. Unlink the paths before closing the
        // writers on unwind so a late opener cannot get stuck.
        let exit = hold_fifo(&dir.path().join("exit")).await;
        let fixture = HelperFixture {
            _reader: hold_fifo(&dir.path().join("reader")).await,
            _gate: hold_fifo(&dir.path().join("gate")).await,
            dir,
        };
        let root = fixture.dir.path();
        let agent = root.join("agent");
        std::fs::create_dir(&agent).expect("agent");
        std::fs::write(root.join("script.json"), SCRIPT).expect("script");
        std::fs::write(
            agent.join("auth.json"),
            r#"{
                "faux":{"type":"api_key","key":"!exec 3<reader 4<exit; (read line <&3) >/dev/null & echo $$ $! > ids; mv ids failed.pid; read line <&4; exit 1"},
                "openai":{"type":"api_key","key":"!exec 3<gate; (read line <&3) & echo $$ $! > ids; mv ids waiting.pid; wait"}
            }"#,
        ).expect("auth");
        let mut child = rpc_command(root)
            .env("OVO_CODING_AGENT_DIR", agent)
            .env("OVO_TEST_RPC_HOLD_HANDOFF", "1")
            .spawn()
            .expect("ovo");
        let failed = ready_group(&root.join("failed.pid"), &mut child).await;
        drop(exit);
        let waiting = ready_group(&root.join("waiting.pid"), &mut child).await;
        assert_ne!(failed, waiting);
        (child, fixture, failed, waiting)
    }

    async fn await_group_exit(group: i64) {
        // Observe termination before the runner's ten-second timeout.
        tokio::time::timeout(Duration::from_secs(3), async {
            while !group_members(group).await.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("helper group still alive");
    }

    async fn helpers(first: &str, second: &str, code: i32) {
        let (mut child, _fixture, failed, waiting) = start_helpers().await;
        let pid = child.id().expect("running");
        child
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(b"{\"type\":\"get_state\"}\n")
            .await
            .expect("write");
        acknowledge(&mut child, first).await;
        await_group_exit(waiting).await;
        signal(pid, second).await;
        let output = child.wait_with_output().await.expect("exit");
        assert_eq!(output.status.code(), Some(code));
        check_group(failed).await;
        check_group(waiting).await;
        check_group(pid.into()).await;
        assert_eq!(output.stdout, Vec::<u8>::new());
    }

    enum Handoff {
        Repeat(&'static str),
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

    #[tokio::test]
    async fn switch_rejects_fifo_and_drains_eof() {
        use serde_json::json;
        let dir = tempfile::tempdir().expect("temp");
        std::fs::write(dir.path().join("script.json"), SCRIPT).expect("script");
        let target = dir.path().join("history.jsonl");
        make_fifo(&target).await;
        let mut child = rpc_command(dir.path()).spawn().expect("ovo");
        let mut input = child.stdin.take().expect("stdin");
        let mut lines = BufReader::new(child.stdout.take().expect("stdout")).lines();
        tokio::time::timeout(TIMEOUT, async {
            let state = json!({"type":"get_state"});
            let switch = json!({"id":"fifo","type":"switch_session","sessionPath":target});
            input
                .write_all(format!("{state}\n").as_bytes())
                .await
                .expect("initial state");
            let before = reply(&mut lines).await;
            input
                .write_all(format!("{switch}\n{state}\n").as_bytes())
                .await
                .expect("commands");
            drop(input);
            let failed = reply(&mut lines).await;
            let after = reply(&mut lines).await;
            assert_eq!(failed.get("id"), Some(&json!("fifo")));
            assert_eq!(failed.get("success"), Some(&json!(false)));
            assert!(before.pointer("/data/sessionId").is_some());
            assert_eq!(before, after);
            assert!(lines.next_line().await.expect("read").is_none());
            assert!(child.wait().await.expect("exit").success());
        })
        .await
        .expect("FIFO blocked the session writer");
    }

    async fn startup(first: Option<&str>, handoff: Handoff, code: i32) {
        let dir = tempfile::tempdir().expect("temp");
        let mut command = rpc_command(dir.path());
        if matches!(handoff, Handoff::List) {
            command.arg("--list-models");
        }
        let path = dir.path().join("script.json");
        make_fifo(&path).await;
        let mut child = command.spawn().expect("ovo");
        let pid = child.id().expect("running");
        let mut input = child.stdin.take().expect("stdin");
        let mut stdout = child.stdout.take().expect("stdout");
        let run = async {
            let mut script = open_script(&path, &mut child).await;
            input
                .write_all(b"{\"type\":\"get_state\"}\n")
                .await
                .expect("write");
            if let Some(first) = first {
                acknowledge(&mut child, first).await;
            }
            match handoff {
                Handoff::Repeat(second) => signal(pid, second).await,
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

    async fn reply(
        lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    ) -> serde_json::Value {
        serde_json::from_str(&lines.next_line().await.expect("read").expect("reply")).expect("JSON")
    }

    async fn eof_arm(lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>) {
        let mut cancelled = false;
        while let Some(line) = lines.next_line().await.expect("read") {
            let record: serde_json::Value = serde_json::from_str(&line).expect("JSON");
            assert_ne!(
                record.get("type").and_then(serde_json::Value::as_str),
                Some("bash_execution_update")
            );
            if record.get("command").and_then(serde_json::Value::as_str) == Some("bash") {
                assert_eq!(
                    record,
                    serde_json::json!({"type":"response","command":"bash","id":"live","success":true,
                    "data":{"output":"ready","cancelled":true,"truncated":false}})
                );
                cancelled = true;
            }
        }
        assert!(cancelled, "EOF did not settle the live shell");
    }

    async fn abort_bash_arm(
        input: &mut tokio::process::ChildStdin,
        lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
        group: i64,
    ) {
        input
            .write_all(b"{\"type\":\"abort\"}\n")
            .await
            .expect("abort");
        assert_eq!(
            reply(lines).await,
            serde_json::json!({"type":"response","command":"abort","success":true})
        );
        assert!(
            !group_members(group).await.is_empty(),
            "abort left no live shell group"
        );
        input
            .write_all(b"{\"type\":\"abort_bash\"}\n")
            .await
            .expect("abort shell");
        let mut replies = [reply(lines).await, reply(lines).await];
        replies.sort_by_key(|r| r.get("id").is_some());
        let [cancel, result] = replies;
        assert_eq!(
            cancel,
            serde_json::json!({"type":"response","command":"abort_bash","success":true})
        );
        assert_eq!(
            result,
            serde_json::json!({"type":"response","command":"bash","id":"live","success":true,
            "data":{"output":"ready","cancelled":true,"truncated":false}})
        );
        await_group_exit(group).await;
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
        let _pause = hold_fifo(&dir.path().join("pause")).await;
        let shell = serde_json::json!({
            "type":"bash","id":"live",
            "command":"(read line <pause) & echo $$ $! > running; printf ready; wait"
        });
        input
            .write_all(format!("{shell}\n").as_bytes())
            .await
            .expect("shell");
        assert_eq!(
            reply(&mut lines).await,
            serde_json::json!({"type":"bash_execution_update","id":"live","delta":"ready"})
        );
        let group = ready_group(&dir.path().join("running"), &mut child).await;
        match trigger {
            Trigger::AbortBash => {
                abort_bash_arm(&mut input, &mut lines, group).await;
                drop(input);
            }
            Trigger::BrokenPipe => {
                drop(lines);
                input
                    .write_all(b"{}\n")
                    .await
                    .expect("write to closed output");
            }
            Trigger::Signal(name) => signal(pid, name).await,
            Trigger::Eof => {
                drop(input);
                eof_arm(&mut lines).await;
            }
        }
        assert_eq!(child.wait().await.expect("exit").code(), Some(code));

        check_group(pid.into()).await;
        await_group_exit(group).await;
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

    async fn group_members(group: i64) -> Vec<String> {
        tokio::task::spawn_blocking(move || common::live_group_members(group))
            .await
            .expect("ps")
    }

    async fn check_group(group: i64) {
        assert_eq!(group_members(group).await, Vec::<String>::new());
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
            |_| async {
                Startup::Session(
                    startup.await.expect("ready"),
                    ovo_rpc::rpc::CatalogStartup::Refresh,
                )
            },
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
            assert_eq!(server.as_mut().now_or_never(), Some(code));
            release.send(()).expect("release");
        } else {
            pending();
            release.send(()).expect("release");
            assert_eq!(server.await, code);
            assert!(session.read_session(|_| ()).await.is_err());
        }
        read.await.expect("join");
        assert_eq!(output.await.expect("writer closed"), flushes);
        check_child(child, group).await;
    }

    /// parity: AI-CATALOG-REMOTE
    #[cfg(unix)]
    #[tokio::test]
    async fn catalog_signal() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let dir = tempfile::tempdir().expect("temp");
        let agent = dir.path().join("agent");
        std::fs::create_dir_all(&agent).expect("agent");
        std::fs::write(
            agent.join("models.json"),
            serde_json::json!({
                "providers": {
                    "openai": { "apiKey": "synthetic-openai-key" }
                }
            })
            .to_string(),
        )
        .expect("models.json");
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .mount(&server)
            .await;
        let fifo = dir.path().join("script.json");
        make_fifo(&fifo).await;
        let mut child = rpc_command(dir.path())
            .env("OVO_CODING_AGENT_DIR", &agent)
            .env("OVO_TEST_CATALOG_BASE_URL", server.uri())
            .spawn()
            .expect("spawn");
        let _stdin = child.stdin.take();
        let pid = child.id().expect("running");
        let status = tokio::time::timeout(TIMEOUT, async {
            let mut script = open_script(&fifo, &mut child).await;
            acknowledge(&mut child, "-TERM").await;
            script.write_all(SCRIPT.as_bytes()).await.expect("release");
            drop(script);
            child.wait_with_output().await.expect("wait")
        })
        .await
        .expect("catalog_signal hung");
        assert_eq!(status.status.code(), Some(143));
        assert_eq!(status.stdout, Vec::<u8>::new());
        check_group(pid.into()).await;
        assert_eq!(
            server.received_requests().await.unwrap_or_default().len(),
            0,
            "pre-handoff SIGTERM must make zero catalog HTTP GETs"
        );
    }
}
