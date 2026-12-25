//! Differential RPC transcripts and independently scheduled queries.
#![cfg(unix)]
mod common;
#[path = "common/rpc.rs"]
mod rpc;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use ovo_rpc::rpc::run_rpc_mode;
    use ovo_tools::LocalExecutor;
    use tokio::sync::mpsc;

    struct Output(mpsc::Sender<Vec<u8>>);

    impl std::io::Write for Output {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0
                .blocking_send(bytes.to_vec())
                .map_err(|_| std::io::ErrorKind::BrokenPipe)?;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn replay(name: &str) {
        let case = ovo_testkit::support::vector_cases("vectors/harness/rpc.json")
            .into_iter()
            .find(|case| case["name"] == name)
            .expect("RPC case");
        super::rpc::replay(&case);
    }

    /// parity: RPC-FRAMING
    /// parity: RPC-SHUTDOWN
    /// parity: RPC-RESPONSE
    #[test]
    fn responses_match_pi() {
        replay("responses");
    }

    #[tokio::test]
    async fn independent_commands_can_overtake() {
        let dir = tempfile::tempdir().expect("temp");
        let cwd = dir.path();
        let mut options = ovo_host::HostOptions::new(
            cwd.to_owned(),
            ovo_config::AgentDir::new(cwd.join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let session = Arc::clone(runtime.session());
        let (entered, blocked) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let read = tokio::spawn(async move {
            session
                .read_session(move |_| {
                    entered.send(()).expect("ready");
                    wait.recv_timeout(Duration::from_secs(30)).expect("release");
                })
                .await
                .expect("read");
        });
        blocked.await.expect("blocked");
        let (tx, mut rx) = mpsc::channel(2);
        let lines = b"{\"type\":\"get_state\",\"id\":\"a\"}\n{\"type\":\"unknown\",\"id\":\"z\"}\n";
        let server = run_rpc_mode(
            runtime,
            executor,
            tokio::runtime::Handle::current(),
            lines.as_slice(),
            Box::new(Output(tx)),
            futures::stream::pending(),
            |_| {},
        );
        let client = async {
            let first = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await;
            release.send(()).expect("release");
            read.await.expect("join");
            let record: serde_json::Value = serde_json::from_slice(
                &first
                    .expect("second command blocked behind get_state")
                    .expect("first"),
            )
            .expect("response");
            assert_eq!(record["id"], "z");
            let state: serde_json::Value =
                serde_json::from_slice(&rx.recv().await.expect("second")).expect("state");
            assert_eq!(state["id"], "a");
        };
        assert_eq!(tokio::join!(server, client).0, 0);
    }
}
