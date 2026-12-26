//! LF-delimited RPC over a single session and pair of byte streams.

use std::io::Write;
use std::ops::ControlFlow;
use std::sync::Arc;

use futures::{Stream, StreamExt as _};
use ovo_harness::AgentSessionRuntime;
use ovo_tools::LocalExecutor;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::task::JoinSet;

use crate::jsonl::JsonlLines;
use crate::output::{StdoutWriteError, StdoutWriter};
use crate::protocol::dispatch;

/// Signals that initiate RPC shutdown.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShutdownSignal {
    /// SIGTERM skips the final stdout flush.
    Term,
    /// SIGHUP drains stdout before returning.
    Hup,
}

impl ShutdownSignal {
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Term => 143,
            Self::Hup => 129,
        }
    }
}

/// Register the process termination signals before starting the session.
///
/// # Errors
/// Returns an I/O error if a signal handler cannot be installed.
#[cfg(unix)]
pub fn shutdown_signals() -> std::io::Result<impl Stream<Item = ShutdownSignal> + Unpin> {
    use futures::stream::{poll_fn, select};
    use tokio::signal::unix::{SignalKind, signal};

    let mut term = signal(SignalKind::terminate())?;
    let mut hup = signal(SignalKind::hangup())?;
    Ok(select(
        poll_fn(move |cx| term.poll_recv(cx)).map(|()| ShutdownSignal::Term),
        poll_fn(move |cx| hup.poll_recv(cx)).map(|()| ShutdownSignal::Hup),
    ))
}

#[derive(Debug, thiserror::Error)]
enum RpcError {
    #[error("stdin read failed: {0}")]
    Read(#[from] std::io::Error),
    #[error("RPC task failed: {0}")]
    Task(#[from] tokio::task::JoinError),
    #[error(transparent)]
    Encode(#[from] ovo_ai::json::JsonError),
    #[error(transparent)]
    Write(#[from] StdoutWriteError),
}

struct Dispatcher {
    runtime: AgentSessionRuntime,
    writer: StdoutWriter,
    handle: tokio::runtime::Handle,
    pending: JoinSet<Result<Option<String>, ovo_ai::json::JsonError>>,
}

impl Dispatcher {
    async fn start(&mut self, line: String) -> Result<(), RpcError> {
        const MAX_IN_FLIGHT: usize = 256;
        if self.pending.len() == MAX_IN_FLIGHT
            && let Some(result) = self.pending.join_next().await
        {
            self.emit(result??).await?;
        }
        let session = Arc::clone(self.runtime.session());
        self.pending
            .spawn_on(async move { dispatch(&session, &line).await }, &self.handle);
        Ok(())
    }

    async fn emit(&mut self, record: Option<String>) -> Result<(), RpcError> {
        if let Some(record) = record {
            self.writer.write(record).await?;
            self.writer.drain().await?;
        }
        Ok(())
    }

    async fn finish(&mut self, tail: Option<String>) -> Result<(), RpcError> {
        if let Some(line) = tail {
            self.start(line).await?;
        }
        while let Some(result) = self.pending.join_next().await {
            self.emit(result??).await?;
        }
        Ok(())
    }

    async fn serve(
        &mut self,
        input: &mut (impl AsyncRead + Unpin),
    ) -> Result<Option<String>, RpcError> {
        let mut lines = JsonlLines::default();
        let mut bytes = [0; 8192];
        loop {
            let count = tokio::select! {
                result = input.read(&mut bytes) => result?,
                Some(result) = self.pending.join_next() => { self.emit(result??).await?; continue; }
            };
            if count == 0 {
                return Ok(lines.finish());
            }
            for line in lines.push(bytes.split_at(count).0) {
                self.start(line).await?;
            }
        }
    }
}

/// Observe shutdown through startup, service and disposal.
///
/// Startup must yield while blocked. Only a startup that wins the handoff
/// can return an early result to the caller for publication.
/// The caller owns process exit and abandons blocked work on a second signal.
pub async fn run_rpc_mode<E>(
    startup: impl Future<Output = ControlFlow<E, AgentSessionRuntime>>,
    executor: Arc<LocalExecutor>,
    handle: tokio::runtime::Handle,
    mut input: impl AsyncRead + Unpin,
    output: Box<dyn Write + Send>,
    signals: impl Stream<Item = ShutdownSignal> + Unpin,
    report: impl Fn(&str),
) -> ControlFlow<E, u8> {
    let mut signals = signals.fuse().inspect(|_| executor.kill_all());
    let stdout = StdoutWriter::spawn(output, &handle);
    let mut startup = std::pin::pin!(async { (startup.await, stdout) });
    let mut dispatcher = None;
    let serve = async {
        let (started, writer) = startup.as_mut().await;
        let live = dispatcher.insert(Dispatcher {
            runtime: started?,
            writer,
            handle,
            pending: JoinSet::new(),
        });
        ControlFlow::Continue(live.serve(&mut input).await)
    };
    let (initiator, tail) = tokio::select! {
        biased;
        Some(signal) = signals.next() => (Some(signal), Ok(None)),
        result = serve => (None, result?),
    };
    let cleanup = async {
        let (writer, result) = if let Some(mut live) = dispatcher {
            let result = match tail {
                Ok(tail) if initiator.is_none() => live.finish(tail).await,
                Ok(_) => Ok(()),
                Err(error) => Err(error),
            };
            live.pending.shutdown().await;
            live.runtime.dispose().await;
            (live.writer, result)
        } else {
            // A signal won before handoff. Reclaim a late session without reading stdin.
            let (started, writer) = startup.await;
            if let ControlFlow::Continue(runtime) = started {
                runtime.dispose().await;
            }
            (writer, Ok(()))
        };
        drop(input);
        if initiator != Some(ShutdownSignal::Term) {
            writer.finish().await?;
        }
        result
    };
    let repeated = async {
        if initiator.is_none() {
            signals.next().await?;
        }
        signals.next().await
    };
    let code = tokio::select! {
        biased;
        Some(signal) = repeated => return ControlFlow::Continue(signal.code()),
        result = cleanup => match result {
            Ok(()) => initiator.map_or(0, ShutdownSignal::code),
            Err(error) => {
                report(&error.to_string());
                1
            }
        }
    };
    executor.kill_all();
    ControlFlow::Continue(code)
}
