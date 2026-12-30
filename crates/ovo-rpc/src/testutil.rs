//! In-process harness fixtures shared by the print and RPC loop tests.

use std::io::Write;
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use ovo_harness::{AgentSession, AgentSessionRuntime};

/// Spawn driver backed by the ambient Tokio runtime.
pub(crate) struct TokioSpawn;

impl ovo_agent::Spawn for TokioSpawn {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        drop(tokio::spawn(task));
    }
}

struct TestSessionFactory {
    models: Arc<ovo_ai::models::Models>,
    executor: Arc<dyn ovo_tools::Executor>,
    sources: Arc<dyn ovo_session::Sources>,
    package_dir: std::path::PathBuf,
}

fn factory_error(error: ovo_harness::CreateError) -> ovo_harness::FactoryError {
    Box::new(error)
}

impl ovo_harness::SessionFactory for TestSessionFactory {
    fn create(
        &self,
        request: ovo_harness::SessionRequest,
    ) -> BoxFuture<'_, Result<ovo_harness::CreatedSession, ovo_harness::FactoryError>> {
        Box::pin(async move {
            let options = ovo_harness::AgentSessionOptions::new(
                request.cwd.clone(),
                Arc::clone(&self.models),
                ovo_config::SettingsManager::in_memory(serde_json::Map::new()),
                Arc::clone(&self.executor),
                Arc::new(TokioSpawn),
                Arc::clone(&self.sources),
                self.package_dir.clone(),
            );
            let session = AgentSession::new(options, request.manager)
                .await
                .map_err(factory_error)?;
            Ok(ovo_harness::CreatedSession::new(session, Vec::new()))
        })
    }
}

/// An in-memory session runtime driven by the scripted provider.
///
/// # Panics
/// Panics when the in-memory session or the runtime fails to start.
pub(crate) async fn test_runtime(
    cwd: &std::path::Path,
    faux: &ovo_testkit::faux::FauxProvider,
    executor: &Arc<ovo_tools::LocalExecutor>,
) -> AgentSessionRuntime {
    let models = ovo_ai::models::create_models(ovo_ai::models::CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let sources: Arc<dyn ovo_session::Sources> = Arc::new(ovo_session::SystemSources);
    let session = ovo_session::Session::new(
        &cwd.to_string_lossy(),
        ovo_session::NewSessionOptions::default(),
        Arc::clone(&sources),
    )
    .expect("in-memory session");
    let manager = ovo_session::SessionManager::in_memory(session);
    let store = ovo_session::SessionStore::new(cwd.join("agent"), Arc::clone(&sources));
    let factory = Arc::new(TestSessionFactory {
        models,
        executor: Arc::<ovo_tools::LocalExecutor>::clone(executor),
        sources,
        package_dir: cwd.to_path_buf(),
    });
    AgentSessionRuntime::start(
        store,
        factory,
        ovo_harness::SessionRequest::new(cwd.to_path_buf(), manager),
    )
    .await
    .expect("runtime")
}

struct CaptureState {
    bytes: Vec<u8>,
    drop_thread: Option<String>,
}

/// Observation handle for a [`Capture`] writer.
pub(crate) struct Captured {
    state: Arc<Mutex<CaptureState>>,
}

impl Captured {
    /// Everything written so far.
    ///
    /// # Panics
    /// Panics when the bytes are not UTF-8.
    #[must_use]
    pub(crate) fn text(&self) -> String {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        String::from_utf8(state.bytes.clone()).expect("utf8")
    }

    /// The name of the thread that dropped the writer, once dropped.
    /// `Some("<unnamed>")` is an unnamed thread.
    #[must_use]
    pub(crate) fn drop_thread(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drop_thread
            .clone()
    }
}

/// A writer that records its bytes and the thread it is dropped on. The
/// `ovo-stdout` writer thread owns whatever `run_rpc_mode` hands it, so the
/// drop site proves whether the writer thread was spawned at all.
pub(crate) struct Capture {
    state: Arc<Mutex<CaptureState>>,
}

impl Capture {
    /// Build the writer and its observation handle.
    #[must_use]
    pub(crate) fn new() -> (Self, Captured) {
        let state = Arc::new(Mutex::new(CaptureState {
            bytes: Vec::new(),
            drop_thread: None,
        }));
        (
            Self {
                state: Arc::clone(&state),
            },
            Captured { state },
        )
    }
}

impl Write for Capture {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bytes
            .extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("<unnamed>").to_owned();
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drop_thread = Some(name);
    }
}
