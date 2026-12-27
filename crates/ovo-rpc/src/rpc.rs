//! LF-delimited RPC over a single session and pair of byte streams.

use std::io::Write;
use std::sync::Arc;

use futures::{FutureExt as _, Stream, StreamExt as _};
use ovo_harness::{AgentSessionRuntime, SessionEvent, SessionEvents};
use ovo_tools::LocalExecutor;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

use crate::jsonl::{JsonlEncoder, JsonlLines};
use crate::output::{StdoutWriteError, StdoutWriter};
use crate::protocol::{Output, Replies, dispatch};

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
    #[error(transparent)]
    Projection(#[from] crate::JsonEventError),
    #[error("RPC event stream closed unexpectedly")]
    Closed,
}

struct Dispatcher {
    runtime: AgentSessionRuntime,
    handle: tokio::runtime::Handle,
    pending: JoinSet<Result<(), ovo_ai::json::JsonError>>,
}

impl Dispatcher {
    async fn start(&mut self, line: String, replies: &Replies) -> Result<(), RpcError> {
        const MAX_IN_FLIGHT: usize = 256;
        if self.pending.len() == MAX_IN_FLIGHT
            && let Some(result) = self.pending.join_next().await
        {
            result??;
        }
        let session = Arc::clone(self.runtime.session());
        let replies = replies.clone();
        self.pending.spawn_on(
            async move { dispatch(&session, &line, replies).await },
            &self.handle,
        );
        Ok(())
    }

    async fn serve(
        &mut self,
        input: &mut (impl AsyncRead + Unpin),
        replies: &Replies,
    ) -> Result<Option<String>, RpcError> {
        let mut lines = JsonlLines::default();
        let mut bytes = [0; 8192];
        loop {
            let count = tokio::select! {
                result = input.read(&mut bytes) => result?,
                Some(result) = self.pending.join_next() => { result??; continue; }
            };
            if count == 0 {
                return Ok(lines.finish());
            }
            for line in lines.push(bytes.split_at(count).0) {
                self.start(line, replies).await?;
            }
        }
    }

    async fn drive(
        &mut self,
        input: &mut (impl AsyncRead + Unpin),
        writer: &mut StdoutWriter,
        shutdown: &mut watch::Receiver<Option<ShutdownSignal>>,
        report: &mut impl FnMut(&str),
    ) -> Result<bool, RpcError> {
        let (output, requests) = mpsc::channel(1);
        let (stop, closing) = watch::channel(());
        let replies = Replies { output, closing };
        let events = self.runtime.session().subscribe();
        let mut forwarder = std::pin::pin!(forward(events, requests, stop, writer, report));
        let tail = tokio::select! {
            biased;
            _ = shutdown.changed() => return Ok(false),
            result = &mut forwarder => return result.map(|()| true),
            result = self.serve(input, &replies) => result?,
        };
        let finish = async move {
            if let Some(line) = tail {
                self.start(line, &replies).await?;
            }
            drop(replies.output.send(Output::Eof).await);
            drop(replies);
            while let Some(result) = self.pending.join_next().await {
                result??;
            }
            Ok(())
        };
        tokio::try_join!(finish, forwarder)?;
        Ok(true)
    }
}

async fn emit(writer: &mut StdoutWriter, record: String) -> Result<(), RpcError> {
    writer.write(record).await?;
    writer.drain().await?;
    Ok(())
}

async fn event(writer: &mut StdoutWriter, event: &SessionEvent) -> Result<(), RpcError> {
    emit(writer, JsonlEncoder::encode(&crate::to_json_event(event)?)?).await
}

async fn forward(
    stream: SessionEvents,
    mut requests: mpsc::Receiver<Output>,
    stop: watch::Sender<()>,
    writer: &mut StdoutWriter,
    report: &mut impl FnMut(&str),
) -> Result<(), RpcError> {
    let mut subscription = Some((stream, stop));
    loop {
        let request = if let Some((events, _)) = &mut subscription {
            tokio::select! {
                biased;
                request = requests.recv() => request,
                item = events.next() => {
                    event(writer, &item.ok_or(RpcError::Closed)?).await?;
                    continue;
                }
            }
        } else {
            requests.recv().await
        };
        let Some(request) = request else {
            return Ok(());
        };
        if let Some((events, _)) = &mut subscription
            && matches!(request, Output::Reply(_) | Output::Start(..))
        {
            // A fixed prefix orders prior emissions without waiting for a busy producer to go idle.
            for _ in 0..events.size_hint().0 {
                event(writer, &events.next().await.ok_or(RpcError::Closed)?).await?;
            }
        }
        match request {
            Output::Reply(record) => emit(writer, record).await?,
            Output::Start(record, ready) if subscription.is_some() => {
                emit(writer, record).await?;
                ready.send(()).map_err(|()| RpcError::Closed)?;
            }
            Output::Diagnostic(message) => report(&message),
            Output::Start(..) => {}
            // Release the subscriber before waking handlers to cancel active work.
            Output::Eof => subscription = None,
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
    mut report: impl FnMut(&str),
) -> u8 {
    let mut signals = signals.fuse().inspect(|_| executor.kill_all());
    let (stop, mut shutdown) = watch::channel(None);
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
                    handle,
                    pending: JoinSet::new(),
                };
                let stopped = live
                    .drive(&mut input, &mut writer, &mut shutdown, &mut report)
                    .await;
                live.pending.shutdown().await;
                live.runtime.dispose().await;
                stopped.map(|eof| eof.then_some(())).transpose()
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
