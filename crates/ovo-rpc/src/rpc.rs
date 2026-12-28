//! LF-delimited RPC over a single session and pair of byte streams.

use std::io::Write;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use futures::{FutureExt as _, Stream, StreamExt as _};
use ovo_harness::{AgentSession, AgentSessionRuntime, SessionEvent, SessionEvents};
use ovo_tools::LocalExecutor;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::sync::{mpsc, oneshot, watch};

use crate::jsonl::{JsonlEncoder, JsonlLines};
use crate::output::{StdoutWriteError, StdoutWriter};
use crate::protocol::{Decoded, Output, Replies, Request};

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
    #[error(transparent)]
    Encode(#[from] ovo_ai::json::JsonError),
    #[error(transparent)]
    Write(#[from] StdoutWriteError),
    #[error(transparent)]
    Projection(#[from] crate::JsonEventError),
    #[error("RPC event stream closed unexpectedly")]
    Closed,
}

const MAX_IN_FLIGHT: usize = 256;

struct Dispatcher {
    session: Arc<AgentSession>,
    pending: FuturesUnordered<BoxFuture<'static, Result<(), ovo_ai::json::JsonError>>>,
}

impl Dispatcher {
    async fn start(&mut self, line: String, replies: &Replies) -> Result<(), RpcError> {
        // Reserve independent admission for cancellation, never wait for
        // the very operation that the next record might cancel.
        let record = match Request::decode(&line)? {
            Decoded::Ignore => return Ok(()),
            Decoded::Run(request) if self.has_capacity(&request) => {
                self.pending.push(
                    request
                        .dispatch(Arc::clone(&self.session), replies.clone())
                        .boxed(),
                );
                return Ok(());
            }
            Decoded::Run(request) => request.busy()?,
            Decoded::Reject(record) => record,
        };
        let mut send = std::pin::pin!(replies.output.send(Output::Reply(record)));
        loop {
            tokio::select! {
                _ = &mut send => return Ok(()),
                Some(result) = self.pending.next() => result?,
            }
        }
    }

    fn has_capacity(&self, request: &Request) -> bool {
        let limit = if request.is_control() {
            MAX_IN_FLIGHT + 2
        } else {
            MAX_IN_FLIGHT
        };
        self.pending.len() < limit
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
                biased;
                result = input.read(&mut bytes) => result?,
                Some(result) = self.pending.next() => { result?; continue; }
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
        let (output, requests) = mpsc::channel(MAX_IN_FLIGHT);
        let (stop, closing) = watch::channel(());
        let replies = Replies { output, closing };
        let mut forward = Forwarder {
            events: self.session.subscribe(),
            requests,
            reply: None,
            backlog: 0,
            acknowledgement: None,
            session: Arc::clone(&self.session),
            stop: Some(stop),
        };
        // Poll handlers and admission under one owner. Closing the route
        // cannot race a queue insertion, even on a multi-worker runtime.
        let stopped = tokio::select! {
            biased;
            _ = shutdown.changed() => Ok(None),
            result = forward.run(writer, report) => result.and(Err(RpcError::Closed)),
            result = self.serve(input, &replies) => result.map(Some),
        };
        forward.events.close();
        forward.stop = None;
        self.session.abort_bash();
        let Some(tail) = stopped? else {
            return Ok(false);
        };
        let finish = async move {
            if let Some(line) = tail {
                self.start(line, &replies).await?;
            }
            drop(replies);
            self.settle().await
        };
        tokio::try_join!(finish, forward.run(writer, report))?;
        Ok(true)
    }

    async fn settle(&mut self) -> Result<(), RpcError> {
        while let Some(result) = self.pending.next().await {
            result?;
        }
        Ok(())
    }
}

// EOF may interrupt any await. Keep both the fixed event prefix and the
// acknowledgement of the already-submitted record across that boundary.
struct Forwarder {
    session: Arc<AgentSession>,
    events: SessionEvents,
    requests: mpsc::Receiver<Output>,
    reply: Option<Output>,
    backlog: usize,
    acknowledgement: Option<oneshot::Sender<()>>,
    stop: Option<watch::Sender<()>>,
}

impl Forwarder {
    async fn run(
        &mut self,
        writer: &mut StdoutWriter,
        report: &mut impl FnMut(&str),
    ) -> Result<(), RpcError> {
        loop {
            writer.drain().await?;
            if let Some(ready) = self.acknowledgement.take()
                && self.stop.is_some()
            {
                ready.send(()).map_err(|()| RpcError::Closed)?;
            }
            if self.backlog > 0 {
                let event = self.events.next().await.ok_or(RpcError::Closed)?;
                self.backlog -= 1;
                submit_event(writer, &event)?;
            } else if let Some(reply) = self.reply.take() {
                self.submit(reply, writer, report)?;
            } else {
                tokio::select! {
                    biased;
                    request = self.requests.recv() => {
                        self.reply = request;
                        self.backlog = self.events.size_hint().0;
                        if self.reply.is_none() && self.backlog == 0 { return Ok(()); }
                    }
                    Some(event) = self.events.next() => {
                        if matches!(event, SessionEvent::AgentSettled { .. }) { report_history_failure(&self.session, report); }
                        submit_event(writer, &event)?;
                    }
                }
            }
        }
    }

    fn submit(
        &mut self,
        reply: Output,
        writer: &mut StdoutWriter,
        report: &mut impl FnMut(&str),
    ) -> Result<(), RpcError> {
        report_history_failure(&self.session, report);
        match reply {
            Output::Reply(record) => writer.submit_drained(record)?,
            Output::Start(id, ready) => {
                let live = self.stop.is_some();
                writer.submit_drained(crate::protocol::start_response(id.as_deref(), live)?)?;
                self.acknowledgement = live.then_some(ready);
            }
            Output::Diagnostic(message) => report(&message),
        }
        Ok(())
    }
}

fn report_history_failure(session: &AgentSession, report: &mut impl FnMut(&str)) {
    if session.take_bash_recording_error().is_some() {
        report("Shell completed but session persistence failed");
    }
}

fn submit_event(writer: &mut StdoutWriter, event: &SessionEvent) -> Result<(), RpcError> {
    writer.submit_drained(JsonlEncoder::encode(&crate::to_json_event(event)?)?)?;
    Ok(())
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
                    session: Arc::clone(runtime.session()),
                    pending: FuturesUnordered::new(),
                };
                let stopped = live
                    .drive(&mut input, &mut writer, &mut shutdown, &mut report)
                    .await;
                // On signal or pipe failure drive dropped both receivers.
                // A shell still owns its cancellation, recording and token cleanup.
                let settled = live.settle().await;
                runtime.dispose().await;
                report_history_failure(&live.session, &mut report);
                stopped
                    .and_then(|eof| settled.map(|()| eof.then_some(())))
                    .transpose()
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
