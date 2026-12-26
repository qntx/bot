//! LF-delimited RPC over a single session and pair of byte streams.

use std::io::Write;
use std::sync::Arc;

use futures::{FutureExt as _, Stream, StreamExt as _};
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

/// A prepared host result. Only a session transfers disposal to the RPC loop.
#[derive(Debug)]
pub enum Startup {
    /// A live session, ready to accept requests.
    Session(AgentSessionRuntime),
    /// Startup failed and the caller already reported the diagnostic.
    Failure,
    /// A complete listing, including its final newline.
    Listing(String),
}

/// Run RPC through startup, service and disposal, returning a process status.
///
/// Supply a Tokio handle, a diagnostic callback and a signal stream connected
/// to host cleanup. Startup must yield so the loop can observe signals. The CLI
/// offloads blocking work to Tokio and exits with the returned status. On Unix
/// it connects the stream to the scoped command runner in `HostOptions`.
///
/// A queued signal takes priority over [`Startup`], even if it arrives during
/// the final startup poll. The loop disposes a late session without accepting
/// requests, discards a late listing and preserves the signal status on late
/// failure. Without a signal, startup failure returns 1.
///
/// EOF drains accepted queries and returns 0 on success, even if one signal
/// arrives during cleanup. If a signal initiates shutdown,
/// [SIGTERM](ShutdownSignal::Term) skips the final flush and returns 143,
/// while [SIGHUP](ShutdownSignal::Hup) waits for it and returns 129.
/// The loop kills tracked executor children on each signal and before
/// normal return.
///
/// The caller prepares the text for [`Startup::Listing`]. Once submitted,
/// a listing drains exactly once, even after one signal. A permanent write
/// failure calls `report` once and returns 1.
///
/// A second signal returns its own status immediately, even during startup,
/// disposal or a blocked write. Bytes already written remain visible and
/// may form only a prefix of the listing.
pub async fn run_rpc_mode(
    startup: impl Future<Output = Startup>,
    executor: Arc<LocalExecutor>,
    handle: tokio::runtime::Handle,
    mut input: impl AsyncRead + Unpin,
    output: Box<dyn Write + Send>,
    signals: impl Stream<Item = ShutdownSignal> + Unpin,
    report: impl Fn(&str),
) -> u8 {
    let mut signals = signals.fuse().inspect(|_| executor.kill_all());
    let (stop, mut shutdown) = tokio::sync::watch::channel(None);
    let mut writer = StdoutWriter::spawn(output, &handle);
    let mut repeated = std::pin::pin!(
        async {
            stop.send_replace(Some(signals.next().await?));
            signals.next().await
        }
        .fuse()
    );
    // A signal can arrive inside the poll that produces the startup result.
    // Give the same signal owner priority again before committing that result.
    let started = tokio::select! {
        biased;
        Some(signal) = &mut repeated => return signal.code(),
        result = startup => result,
    };
    let run = async {
        let service_result = match started {
            Startup::Failure if shutdown.borrow().is_none() => return Ok(1),
            Startup::Listing(text) if shutdown.borrow().is_none() => {
                writer.write(text).await?;
                writer.drain().await?;
                None
            }
            Startup::Failure | Startup::Listing(_) => None,
            Startup::Session(runtime) => {
                let mut live = Dispatcher {
                    runtime,
                    writer,
                    handle,
                    pending: JoinSet::new(),
                };
                let stopped = tokio::select! {
                    biased;
                    _ = shutdown.changed() => None,
                    result = live.serve(&mut input) => Some(match result {
                        Ok(tail) => live.finish(tail).await,
                        Err(error) => Err(error),
                    })
                };
                live.pending.shutdown().await;
                live.runtime.dispose().await;
                writer = live.writer;
                stopped
            }
        };
        drop(input);
        // EOF owns the outcome once service stops, even if disposal sees one signal.
        if service_result.is_some() || *shutdown.borrow() != Some(ShutdownSignal::Term) {
            writer.finish().await?;
        }
        service_result.map_or_else(
            || Ok(shutdown.borrow().map_or(0, ShutdownSignal::code)),
            |result| result.map(|()| 0),
        )
    };
    let code = tokio::select! {
        biased;
        Some(signal) = repeated => return signal.code(),
        result = run => match result {
            Ok(code) => code,
            Err(error) => {
                report(&error.to_string());
                1
            }
        }
    };
    executor.kill_all();
    code
}
