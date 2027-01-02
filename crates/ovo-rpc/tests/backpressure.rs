//! Bound end-to-end progress while stdout cannot drain.

#[cfg(test)]
mod tests {
    #![expect(clippy::indexing_slicing, reason = "assert the exact RPC fields")]
    #![expect(clippy::panic, reason = "unexpected server diagnostics fail the test")]
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ovo_ai::options::StreamOptions;
    use ovo_ai::provider::{ApiDispatch, ChatApi, ProviderSpec, create_provider};
    use ovo_ai::stream::{AssistantStream, DoneReason};
    use ovo_ai::transcript::TranscriptContext;
    use ovo_ai::types::content::TextContent;
    use ovo_ai::types::model::Model;
    use ovo_rpc::rpc::{Startup, run_rpc_mode};
    use ovo_testkit::faux::{FauxOptions, faux_assistant_message, faux_provider};
    use ovo_tools::LocalExecutor;
    use serde_json::Value;
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader, DuplexStream};
    use tokio::sync::watch;

    const DELTAS: usize = 640;

    struct Counted(Arc<AtomicUsize>);

    async fn produce(mut sender: ovo_ai::stream::AssistantStreamSender, count: Arc<AtomicUsize>) {
        sender.start().await.expect("start");
        let index = sender.text_start().await.expect("text");
        let mut text = String::new();
        for n in 0..DELTAS {
            let delta = n.to_string();
            sender.text_delta(index, &delta).await.expect("delta");
            count.fetch_add(1, Ordering::SeqCst);
            text.push_str(&delta);
        }
        sender
            .text_end(
                index,
                TextContent {
                    text,
                    text_signature: None,
                },
            )
            .await
            .expect("end");
        sender.done(DoneReason::Stop).await.expect("done");
    }

    impl ChatApi for Counted {
        fn stream(&self, _: &Model, _: TranscriptContext, _: StreamOptions) -> AssistantStream {
            let count = Arc::clone(&self.0);
            AssistantStream::spawn(faux_assistant_message(vec![]), 1, move |sender| {
                produce(sender, count)
            })
            .expect("producer")
        }
    }

    fn registration(counter: Arc<AtomicUsize>) -> ovo_host::ProviderRegistration {
        let faux = faux_provider(FauxOptions::default()).expect("faux");
        let provider = create_provider(ProviderSpec {
            id: faux.provider.id().to_owned(),
            name: None,
            base_url: None,
            headers: None,
            auth: faux.provider.auth().clone(),
            models: faux.provider.get_all_models().to_vec(),
            api: Some(ApiDispatch::Single(Arc::new(Counted(counter)))),
            images: BTreeMap::new(),
            classifiers: BTreeMap::new(),
            fetch_models: None,
            filter_models: None,
            filter_all_models: None,
        })
        .expect("provider");
        let provider: Arc<dyn ovo_ai::provider::Provider> = Arc::new(provider);
        Arc::new(move |models| {
            models.set_provider(Arc::clone(&provider));
            Ok(())
        })
    }

    struct Pipe(DuplexStream);

    impl std::io::Write for Pipe {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            tokio::runtime::Handle::current().block_on(self.0.write(bytes))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    async fn client(
        mut commands: DuplexStream,
        reader: DuplexStream,
        mut parked: watch::Receiver<usize>,
    ) {
        commands
            .write_all(b"{\"type\":\"prompt\",\"message\":\"go\"}\n")
            .await
            .expect("prompt");
        let mut lines = BufReader::new(reader).lines();
        let first: Value =
            serde_json::from_str(&lines.next_line().await.expect("read").expect("reply"))
                .expect("response");
        assert_eq!(first["data"]["disposition"], "started");
        // The single-thread runtime parks when every runnable task has yielded.
        // Eight non-delta events precede the first delta on the session route.
        let stalled = *parked.wait_for(|n| *n > 0).await.expect("idle");
        // Session route, lazy model dispatch, counted stream and in-flight deliveries.
        assert!(
            (256 - 8..=256 + 16 + 1 + 3).contains(&stalled),
            "producer reached {stalled} without a reader"
        );
        let mut deltas = 0;
        let mut events = Vec::new();
        loop {
            let line = lines.next_line().await.expect("read").expect("event");
            let record: Value = serde_json::from_str(&line).expect("record");
            let kind = record["type"].as_str().expect("type");
            let update = if kind == "message_update" {
                record["assistantMessageEvent"]["type"]
                    .as_str()
                    .expect("update")
            } else {
                ""
            };
            match (kind, update) {
                ("message_update", "text_delta") => {
                    assert_eq!(events.last().map(String::as_str), Some("text_start"));
                    assert_eq!(record["assistantMessageEvent"]["delta"], deltas.to_string());
                    deltas += 1;
                }
                ("message_update", other) => events.push(other.to_owned()),
                _ => events.push(kind.to_owned()),
            }
            if kind == "agent_settled" {
                break;
            }
        }
        assert_eq!(deltas, DELTAS);
        assert_eq!(
            events,
            [
                "agent_start",
                "turn_start",
                "message_start",
                "message_end",
                "message_start",
                "message_end",
                "message_start",
                "text_start",
                "text_end",
                "message_end",
                "turn_end",
                "agent_end",
                "agent_settled"
            ]
        );
        drop(commands);
        assert!(lines.next_line().await.expect("EOF").is_none());
    }

    async fn exchange(counter: Arc<AtomicUsize>, parked: watch::Receiver<usize>) {
        let dir = tempfile::tempdir().expect("directory");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        options.model.pattern = Some("faux/faux-1".into());
        options.providers.push(registration(counter));
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let (commands, input) = tokio::io::duplex(64);
        let (reader, output) = tokio::io::duplex(32);
        let server = run_rpc_mode(
            |_| {
                std::future::ready(Startup::Session(
                    runtime,
                    ovo_rpc::rpc::CatalogStartup::RestoreOnly,
                ))
            },
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Pipe(output)),
            futures::stream::pending(),
            |e| panic!("{e}"),
        );
        assert_eq!(tokio::join!(server, client(commands, reader, parked)).0, 0);
    }

    /// parity: RPC-BACKPRESSURE
    #[test]
    fn slow_reader_bounds_progress() {
        let counter = Arc::new(AtomicUsize::new(0));
        let progress = Arc::clone(&counter);
        let (idle, parked) = watch::channel(0);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .on_thread_park(move || {
                let count = progress.load(Ordering::SeqCst);
                idle.send_if_modified(|last| {
                    let changed = count != *last;
                    *last = count;
                    changed
                });
            })
            .build()
            .expect("runtime")
            .block_on(exchange(counter, parked));
    }

    struct StalledProvider {
        inner: Arc<dyn ovo_ai::provider::Provider>,
        started: Arc<tokio::sync::Notify>,
        calls: Arc<AtomicUsize>,
    }

    impl ovo_ai::provider::Provider for StalledProvider {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn auth(&self) -> &ovo_ai::provider::ProviderAuth {
            self.inner.auth()
        }
        fn get_models(&self) -> Arc<[Model]> {
            self.inner.get_models()
        }
        fn get_all_models(&self) -> Arc<[ovo_ai::types::model::AnyModel]> {
            self.inner.get_all_models()
        }
        fn refresh_models(&self) -> Option<&dyn ovo_ai::provider::RefreshModels> {
            Some(self)
        }
        fn stream(&self, m: &Model, c: TranscriptContext, o: StreamOptions) -> AssistantStream {
            self.inner.stream(m, c, o)
        }
        fn stream_simple(
            &self,
            m: &Model,
            c: TranscriptContext,
            o: ovo_ai::options::SimpleStreamOptions,
        ) -> AssistantStream {
            self.inner.stream_simple(m, c, o)
        }
    }

    impl ovo_ai::provider::RefreshModels for StalledProvider {
        fn refresh(
            &self,
            context: ovo_ai::provider::RefreshModelsContext,
        ) -> ovo_ai::provider::BoxFuture<'_, Result<(), ovo_ai::models_error::ModelsError>>
        {
            if !context.allow_network {
                return Box::pin(std::future::ready(Ok(())));
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.notify_one();
            Box::pin(async move {
                context.signal.cancelled().await;
                Ok(())
            })
        }
    }

    /// parity: AI-CATALOG-REMOTE
    #[tokio::test(start_paused = true)]
    async fn rpc_catalog_start() {
        use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};

        let dir = tempfile::tempdir().expect("temp");
        let mut options = ovo_host::HostOptions::new(
            dir.path().to_owned(),
            ovo_config::AgentDir::new(dir.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let started = Arc::new(tokio::sync::Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let local = faux_provider(FauxOptions::default())
            .expect("faux")
            .provider;
        runtime.session().models().clear_providers();
        runtime
            .session()
            .models()
            .set_provider(Arc::new(StalledProvider {
                inner: local,
                started: Arc::clone(&started),
                calls: Arc::clone(&calls),
            }));

        let (mut commands, input) = tokio::io::duplex(256);
        let (reader, output) = tokio::io::duplex(4096);
        let mut errors = Vec::new();
        let server = run_rpc_mode(
            |_| {
                std::future::ready(Startup::Session(
                    runtime,
                    ovo_rpc::rpc::CatalogStartup::Refresh,
                ))
            },
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(Pipe(output)),
            futures::stream::pending(),
            |error| errors.push(error.to_owned()),
        );
        let client = async move {
            started.notified().await;
            commands
                .write_all(b"{\"id\":\"q1\",\"type\":\"get_state\"}\n")
                .await
                .expect("write query");
            let mut lines = BufReader::new(reader).lines();
            let reply = lines.next_line().await.expect("line").expect("reply");
            let parsed: Value = serde_json::from_str(&reply).expect("valid jsonl");
            assert_eq!(parsed["id"], "q1");
            assert_eq!(parsed["success"], true);
            tokio::time::advance(std::time::Duration::from_secs(15)).await;
            tokio::task::yield_now().await;
            drop(commands);
            assert!(lines.next_line().await.expect("eof").is_none());
        };
        assert_eq!(tokio::join!(server, client).0, 0);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(errors, vec!["Model catalog refresh timed out"]);
    }
}
