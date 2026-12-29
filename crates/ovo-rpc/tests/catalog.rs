//! RPC catalog ownership without network or real timers.

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use ovo_ai::models_error::{ModelsError, ModelsErrorCode};
    use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
    use ovo_ai::provider::{
        BoxFuture, ModelsPublication, PersistAction, Provider, ProviderAuth, RefreshModels,
        RefreshModelsContext,
    };
    use ovo_ai::stream::AssistantStream;
    use ovo_ai::transcript::TranscriptContext;
    use ovo_ai::types::model::{AnyModel, Model};
    use ovo_rpc::rpc::{CatalogRefresh, Startup, run_rpc_mode};
    use ovo_testkit::faux::{FauxOptions, faux_provider};
    use ovo_tools::LocalExecutor;
    use tokio::sync::mpsc;

    struct Dynamic {
        local: Arc<dyn Provider>,
        started: mpsc::UnboundedSender<RefreshModelsContext>,
        fail: bool,
        replace: std::sync::Mutex<Option<std::sync::Weak<ovo_ai::models::Models>>>,
    }

    impl Provider for Dynamic {
        fn id(&self) -> &str {
            self.local.id()
        }
        fn name(&self) -> &str {
            self.local.name()
        }
        fn auth(&self) -> &ProviderAuth {
            self.local.auth()
        }
        fn get_models(&self) -> Arc<[Model]> {
            self.local.get_models()
        }
        fn get_all_models(&self) -> Arc<[AnyModel]> {
            self.local.get_all_models()
        }
        fn refresh_models(&self) -> Option<&dyn RefreshModels> {
            let replace = self
                .replace
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(registry) = replace {
                registry.upgrade()?.set_provider(Arc::clone(&self.local));
            }
            Some(self)
        }
        fn stream(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: StreamOptions,
        ) -> AssistantStream {
            self.local.stream(model, context, options)
        }
        fn stream_simple(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: SimpleStreamOptions,
        ) -> AssistantStream {
            self.local.stream_simple(model, context, options)
        }
    }

    impl RefreshModels for Dynamic {
        fn refresh(&self, context: RefreshModelsContext) -> BoxFuture<'_, Result<(), ModelsError>> {
            if !context.allow_network {
                return Box::pin(std::future::ready(Ok(())));
            }
            self.started.send(context).expect("refresh observer");
            if self.fail {
                return Box::pin(std::future::ready(Err(ModelsError::new(
                    ModelsErrorCode::ModelSource,
                    "catalog unavailable",
                ))));
            }
            Box::pin(std::future::pending())
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum End {
        Deadline,
        Replacement,
        BeforeRegistration,
        Shutdown,
        Offline,
        Failure,
    }

    async fn check(end: End) {
        let root = tempfile::tempdir().expect("root");
        let mut options = ovo_host::HostOptions::new(
            root.path().to_owned(),
            ovo_config::AgentDir::new(root.path().join("agent")),
            Arc::new(ovo_session::SystemSources),
        );
        options.session.mode = ovo_host::SessionMode::InMemory;
        let executor = Arc::new(LocalExecutor::new());
        let runtime = ovo_host::start(options, Arc::<LocalExecutor>::clone(&executor), |_| {})
            .await
            .expect("host");
        let session = Arc::clone(runtime.session());
        let local = faux_provider(FauxOptions::default())
            .expect("local")
            .provider;
        let (started, mut observed) = mpsc::unbounded_channel();
        session.models().clear_providers();
        session.models().set_provider(Arc::new(Dynamic {
            local: Arc::clone(&local),
            started,
            fail: end == End::Failure,
            replace: std::sync::Mutex::new(
                (end == End::BeforeRegistration).then(|| Arc::downgrade(session.models())),
            ),
        }));
        let refresh = if end == End::Offline {
            CatalogRefresh::Offline
        } else {
            CatalogRefresh::Background
        };
        let (client, input) = tokio::io::duplex(32);
        let mut errors = vec![];
        let server = run_rpc_mode(
            std::future::ready(Startup::Session(runtime, refresh)),
            executor,
            tokio::runtime::Handle::current(),
            input,
            Box::new(std::io::sink()),
            futures::stream::pending(),
            |error| errors.push(error.to_owned()),
        );
        let exercise = async {
            if end == End::Offline {
                tokio::task::yield_now().await;
                drop(client);
                return None;
            }
            let context = tokio::time::timeout(Duration::from_secs(1), observed.recv())
                .await
                .expect("scheduled");
            if end == End::BeforeRegistration {
                assert!(context.is_none(), "retired provider refreshed");
                assert!(Arc::ptr_eq(
                    &session
                        .models()
                        .get_provider(local.id())
                        .expect("replacement"),
                    &local
                ));
                drop(client);
                return None;
            }
            let context = context.expect("network phase");
            assert!(!context.signal.is_cancelled());
            assert_eq!(
                session.available_models().await.expect("local").as_slice(),
                &*local.get_models()
            );
            if end == End::Deadline {
                tokio::time::advance(Duration::from_millis(14_999)).await;
                assert!(!context.signal.is_cancelled());
                tokio::time::advance(Duration::from_millis(1)).await;
                tokio::task::yield_now().await;
                assert!(context.signal.is_cancelled());
            } else if end == End::Replacement {
                session.models().set_provider(local);
                assert!(context.signal.is_cancelled());
            }
            drop(client);
            Some(context)
        };
        let (code, context) = tokio::join!(server, exercise);
        assert_eq!(code, 0);
        assert_eq!(errors, Vec::<String>::new());
        assert!(observed.try_recv().is_err());
        if let Some(context) = context {
            assert!(context.signal.is_cancelled());
            let publication = ModelsPublication {
                persist: PersistAction::Unchanged,
                update: None,
            };
            assert!(!(context.publish)(publication).await.expect("late publish"));
        }
    }

    /// parity: RPC-COMMANDS
    #[tokio::test(start_paused = true)]
    async fn refresh_is_scoped_to_live_rpc() {
        for end in [
            End::Offline,
            End::Deadline,
            End::Shutdown,
            End::Replacement,
            End::BeforeRegistration,
            End::Failure,
        ] {
            check(end).await;
        }
    }
}
