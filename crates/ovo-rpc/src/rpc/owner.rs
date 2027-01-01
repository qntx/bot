//! Serialize session replacements off the async executor. Validation and
//! branch creation can perform synchronous storage operations.

use std::sync::Arc;

use futures::future::BoxFuture;
use ovo_harness::diagnostics::Diagnostic;
use ovo_harness::{AgentSession, AgentSessionRuntime, RebindSession};
use tokio::sync::{mpsc, oneshot};

use super::RpcError;
use crate::protocol::Replacement;

pub(super) enum Transition {
    Retire(oneshot::Sender<()>),
    Bind(Arc<AgentSession>, Vec<Diagnostic>, oneshot::Sender<()>),
    Reply(Result<String, ovo_ai::json::JsonError>),
}

struct Binding(mpsc::Sender<Transition>);

impl Binding {
    async fn acknowledge(&self, change: impl FnOnce(oneshot::Sender<()>) -> Transition) {
        let (ready, wait) = oneshot::channel();
        if self.0.send(change(ready)).await.is_ok() {
            // A closed receiver means the connection is being disposed.
            drop(wait.await);
        }
    }
}

impl RebindSession for Binding {
    fn retire(&mut self) -> BoxFuture<'static, ()> {
        let binding = Self(self.0.clone());
        Box::pin(async move { binding.acknowledge(Transition::Retire).await })
    }

    fn rebind<'a>(&'a mut self, runtime: &'a mut AgentSessionRuntime) -> BoxFuture<'a, ()> {
        let session = Arc::clone(runtime.session());
        let diagnostics = runtime.take_unreported_diagnostics();
        Box::pin(self.acknowledge(move |ready| Transition::Bind(session, diagnostics, ready)))
    }
}

pub(super) struct Owner {
    pub(super) commands: mpsc::Sender<Replacement>,
    pub(super) transitions: mpsc::Receiver<Transition>,
    done: oneshot::Receiver<()>,
}

async fn run(
    mut runtime: AgentSessionRuntime,
    mut requests: mpsc::Receiver<Replacement>,
    updates: mpsc::Sender<Transition>,
) {
    runtime.set_rebind_session(Binding(updates.clone()));
    while let Some(command) = requests.recv().await {
        let reply = tokio::select! {
            biased;
            () = updates.closed() => break,
            reply = command.execute(&mut runtime) => reply,
        };
        if updates.send(Transition::Reply(reply)).await.is_err() {
            break;
        }
    }
    runtime.dispose().await;
}

impl Owner {
    pub(super) fn start(
        runtime: AgentSessionRuntime,
        handle: tokio::runtime::Handle,
    ) -> Result<Self, RpcError> {
        let (commands, requests) = mpsc::channel(1);
        let (updates, transitions) = mpsc::channel(1);
        let (finished, done) = oneshot::channel();
        std::thread::Builder::new()
            .name("ovo-rpc-runtime".into())
            .spawn(move || {
                handle.block_on(run(runtime, requests, updates));
                let _closed = finished.send(());
            })
            .map_err(|_| RpcError::Runtime)?;
        Ok(Self {
            commands,
            transitions,
            done,
        })
    }

    pub(super) async fn dispose(self) -> Result<(), RpcError> {
        drop(self.commands);
        drop(self.transitions);
        self.done.await.map_err(|_| RpcError::Runtime)
    }
}
