//! Differential RPC transcripts and independently scheduled queries.
#![cfg(unix)]
mod common;
#[cfg(test)]
#[path = "common/rpc.rs"]
mod rpc;

#[cfg(test)]
mod tests {
    #![expect(
        clippy::indexing_slicing,
        reason = "wire assertions require these JSON fields"
    )]
    use std::ops::ControlFlow;
    use std::sync::Arc;
    use std::time::Duration;

    use ovo_rpc::rpc::run_rpc_mode;
    use ovo_tools::LocalExecutor;
    use serde_json::{Value, json};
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

    fn case(name: &str) -> Value {
        ovo_testkit::support::vector_cases("vectors/harness/rpc.json")
            .into_iter()
            .find(|case| case["name"] == name)
            .expect("RPC case")
    }

    /// parity: RPC-FRAMING
    /// parity: RPC-SHUTDOWN
    /// parity: RPC-RESPONSE
    #[test]
    fn responses_match_pi() {
        super::rpc::replay(&case("responses"));
    }

    /// parity: RPC-STATE
    #[test]
    fn state_matches_pi() {
        super::rpc::replay(&case("memory"));
        super::rpc::replay(&case("persistent"));
    }

    #[test]
    fn malformed_input_and_empty_text() {
        let mut input = case("memory")["input"].take();
        let mut steps = Vec::new();
        let mut expected = Vec::new();
        let mut check = |line: &str, response: Value| {
            let count = steps.len() + 1;
            steps.push(json!({"send":[line], "waitFor":{"kind":"lines", "count":count}}));
            expected.push(response);
        };
        for line in [
            "null",
            "[]",
            r#"{"id":"x"}"#,
            r#"{"type":1}"#,
            r#"{"type":"get_state","id":null}"#,
            r#"{"type":"get_state","id":42}"#,
        ] {
            check(
                line,
                json!({
                    "type":"response", "command":"parse", "success":false,
                    "error":"Failed to parse command: Invalid command envelope"
                }),
            );
        }
        for since in [Value::Null, json!(5)] {
            let line = json!({"type":"get_entries", "id":"", "since":since});
            check(
                &line.to_string(),
                json!({
                    "type":"response", "command":"get_entries", "id":"", "success":false,
                    "error":"Invalid command: get_entries"
                }),
            );
        }
        check(
            r#"{"$serde_json::private::RawValue":"opaque","type":"get_last_assistant_text"}"#,
            json!({
                "type":"response", "command":"get_last_assistant_text", "success":true, "data":{"text":null}
            }),
        );
        steps.push(json!({"send":[], "waitFor":{"kind":"quiet"}}));
        input["steps"] = steps.into();
        assert_eq!(
            super::rpc::run_case(&input),
            json!({"stdout":expected,"exitCode":0,"stderr":"","files":{}})
        );
    }

    async fn in_memory(
        cwd: &std::path::Path,
    ) -> (ovo_harness::AgentSessionRuntime, Arc<LocalExecutor>) {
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
        (runtime, executor)
    }

    #[tokio::test]
    async fn deep_tree_keeps_every_level() {
        let dir = tempfile::tempdir().expect("temp");
        let (runtime, executor) = in_memory(dir.path()).await;
        let session = runtime.session();
        for _ in 0..2048 {
            session.set_session_name("node").await.expect("append");
        }
        let (tx, mut rx) = mpsc::channel(1);
        let code = run_rpc_mode(
            std::future::ready(ControlFlow::<(), _>::Continue(runtime)),
            executor,
            tokio::runtime::Handle::current(),
            br#"{"type":"get_tree"}"#.as_slice(),
            Box::new(Output(tx)),
            futures::stream::pending(),
            |_| {},
        )
        .await;
        assert_eq!(code, ControlFlow::Continue(0));
        let record = String::from_utf8(rx.recv().await.expect("tree")).expect("UTF-8");
        serde_json::from_str::<serde::de::IgnoredAny>(&record).expect("JSON tree");
        assert_eq!(record.matches(r#""name":"node""#).count(), 2048);
        assert!(record.contains(&"]}".repeat(2048)));
    }

    #[tokio::test]
    async fn independent_commands_can_overtake() {
        let dir = tempfile::tempdir().expect("temp");
        let (runtime, executor) = in_memory(dir.path()).await;
        let session = Arc::clone(runtime.session());
        assert!(session.steer("first".into(), vec![]).await.is_none());
        assert!(session.follow_up("next".into(), vec![]).await.is_none());
        let (release, read) = super::common::block_writer(session).await;
        let (tx, mut rx) = mpsc::channel(2);
        let lines = b"{\"type\":\"get_state\",\"id\":\"a\"}\n{\"type\":\"unknown\",\"id\":\"z\"}\n";
        let server = run_rpc_mode(
            std::future::ready(ControlFlow::<(), _>::Continue(runtime)),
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
            let record: Value = serde_json::from_slice(
                &first
                    .expect("second command blocked behind get_state")
                    .expect("first"),
            )
            .expect("response");
            assert_eq!(record["id"], "z");
            let state: Value =
                serde_json::from_slice(&rx.recv().await.expect("second")).expect("state");
            assert_eq!(state["id"], "a");
            assert_eq!(state["data"]["pendingMessageCount"], 2);
            assert!(state["data"].get("model").is_none());
        };
        assert_eq!(tokio::join!(server, client).0, ControlFlow::Continue(0));
    }
}
