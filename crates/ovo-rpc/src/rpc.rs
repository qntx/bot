// Ported from earendil-works/pi packages/coding-agent/src/main.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-mode.ts (MIT).
//! LF-delimited RPC over a replaceable session and one pair of byte streams.

mod owner;

use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use futures::{FutureExt as _, Stream, StreamExt as _, TryFutureExt as _};
use ovo_ai::models::{ModelsRefreshOptions, ModelsRefreshResult};
use ovo_ext::ExtensionUi;
use ovo_harness::{AgentSession, AgentSessionRuntime, SessionEvent, SessionEvents};
use ovo_tools::LocalExecutor;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use self::owner::{Owner, Transition};
use crate::jsonl::{JsonlEncoder, JsonlLines};
use crate::output::{StdoutWriteError, StdoutWriter};
use crate::protocol::{Control, Decoded, Output, Replacement, Replies, Request, StartPhase};
use crate::ui::{RpcUiHost, UiOutbound, create_ui_bridge};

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
    #[error("RPC reply capacity exceeded; connection closed")]
    Overloaded,
    #[error("RPC session runtime worker failed")]
    Runtime,
    #[error("RPC event stream closed unexpectedly")]
    Closed,
}

const MAX_IN_FLIGHT: usize = 256;

type Handler = BoxFuture<'static, Result<Option<Control>, ovo_ai::json::JsonError>>;

struct LazyWriter {
    output: Option<Box<dyn Write + Send>>,
    writer: Option<StdoutWriter>,
}

impl LazyWriter {
    fn new(output: Box<dyn Write + Send>) -> Self {
        Self {
            output: Some(output),
            writer: None,
        }
    }

    fn ensure_started(
        &mut self,
        handle: &tokio::runtime::Handle,
    ) -> Result<&mut StdoutWriter, RpcError> {
        if self.writer.is_none() {
            let output = self.output.take().ok_or(RpcError::Closed)?;
            self.writer = Some(StdoutWriter::spawn(output, handle)?);
        }
        self.writer.as_mut().ok_or(RpcError::Closed)
    }

    fn has_pending(&self) -> bool {
        self.writer.as_ref().is_some_and(StdoutWriter::has_pending)
    }

    async fn drain(&mut self) -> Result<(), StdoutWriteError> {
        if let Some(writer) = &mut self.writer {
            writer.drain().await?;
        }
        Ok(())
    }

    async fn finish_if_started(self) -> Result<(), StdoutWriteError> {
        if let Some(writer) = self.writer {
            writer.finish().await?;
        }
        Ok(())
    }
}

struct RpcInput<R> {
    reader: R,
    lines: JsonlLines,
    buf: Box<[u8; 8192]>,
    eof: bool,
    buffered: VecDeque<Decoded>,
    overflow: VecDeque<Output>,
    overloaded: bool,
}

impl<R: AsyncRead + Unpin> RpcInput<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            lines: JsonlLines::default(),
            buf: Box::new([0; 8192]),
            eof: false,
            buffered: VecDeque::new(),
            overflow: VecDeque::new(),
            overloaded: false,
        }
    }

    fn push_overflow(&mut self, record: String, ui: &RpcUiHost) {
        if self.overflow.len() < MAX_IN_FLIGHT {
            self.overflow.push_back(Output::Reply(record));
        } else {
            self.overloaded = true;
            ui.close();
        }
    }

    fn push_decoded(
        &mut self,
        decoded: Decoded,
        ui: &RpcUiHost,
        max_buffered: Option<usize>,
    ) -> Result<(), RpcError> {
        let other = match decoded {
            Decoded::UiResponse(response) => {
                ui.respond(response);
                return Ok(());
            }
            Decoded::Ignore => return Ok(()),
            other => other,
        };
        if max_buffered.is_none_or(|cap| self.buffered.len() < cap) {
            self.buffered.push_back(other);
            return Ok(());
        }
        let record = match other {
            Decoded::Run(request) => request.busy()?,
            Decoded::Replace(replacement) => replacement.busy()?,
            Decoded::Reject(record) => record,
            Decoded::UiResponse(_) | Decoded::Ignore => return Ok(()),
        };
        self.push_overflow(record, ui);
        Ok(())
    }

    async fn read_step(
        &mut self,
        ui: &RpcUiHost,
        max_buffered: Option<usize>,
    ) -> Result<(), RpcError> {
        let count = self.reader.read(self.buf.as_mut_slice()).await?;
        if count == 0 {
            self.eof = true;
            if let Some(line) = std::mem::take(&mut self.lines).finish() {
                let decoded = Request::decode(line)?;
                self.push_decoded(decoded, ui, max_buffered)?;
            }
            ui.close();
            return Ok(());
        }
        let batch = self.lines.push(self.buf.split_at(count).0);
        for line in batch {
            let decoded = Request::decode(line)?;
            self.push_decoded(decoded, ui, max_buffered)?;
        }
        Ok(())
    }
}

struct Dispatcher {
    owner: Owner,
    session: Arc<AgentSession>,
    ui: RpcUiHost,
    stop: Option<watch::Sender<()>>,
    refresh: Option<tokio_util::sync::DropGuard>,
    pending: FuturesUnordered<Handler>,
    queries: FuturesUnordered<BoxFuture<'static, Result<(), ovo_ai::json::JsonError>>>,
    reserved: HashSet<Control>,
}

impl Dispatcher {
    // Admission is paused here, but the forwarder keeps draining through
    // abort, persistence and the last event of the outgoing session.
    async fn replace<R: AsyncRead + Unpin>(
        &mut self,
        command: Replacement,
        input: &mut RpcInput<R>,
        replies: &mut Replies,
    ) -> Result<String, RpcError> {
        self.owner
            .commands
            .send(command)
            .await
            .map_err(|_| RpcError::Runtime)?;
        loop {
            let change = tokio::select! {
                biased;
                change = self.owner.transitions.recv() => change.ok_or(RpcError::Runtime)?,
                read = input.read_step(&self.ui, Some(MAX_IN_FLIGHT)), if !input.eof && !input.overloaded => {
                    read?;
                    continue;
                }
                Some(result) = self.pending.next() => {
                    let reservation = result?;
                    if let Some(kind) = reservation { self.reserved.remove(&kind); }
                    continue;
                }
                Some(result) = self.queries.next() => {
                    result?;
                    continue;
                }
            };
            match change {
                Transition::Retire(ready) => {
                    self.refresh = None;
                    let stop = self.stop.take().ok_or(RpcError::Closed)?;
                    stop.send_replace(());
                    self.session.abort_bash();
                    self.ui.cancel_all();
                    self.settle().await?;
                    self.reserved.clear();
                    ready.send(()).map_err(|()| RpcError::Runtime)?;
                }
                Transition::Bind(session, diagnostics, ready) => {
                    let (stop, closing) = watch::channel(());
                    self.stop = Some(stop);
                    self.session = Arc::clone(&session);
                    replies.closing = closing.clone();
                    replies
                        .output
                        .send(Output::Bind {
                            session,
                            closing,
                            diagnostics,
                            ready,
                        })
                        .await
                        .map_err(|_| RpcError::Closed)?;
                }
                Transition::Reply(record) => return Ok(record?),
            }
        }
    }

    // A handler owns either ordinary capacity or its kind's reservation
    // until settlement. Repeated aborts cannot occupy the other kind's slot.
    async fn admit<R: AsyncRead + Unpin>(
        &mut self,
        decoded: Decoded,
        input: &mut RpcInput<R>,
        replies: &mut Replies,
    ) -> Result<Option<String>, RpcError> {
        let request = match decoded {
            Decoded::UiResponse(response) => {
                self.ui.respond(response);
                return Ok(None);
            }
            Decoded::Ignore => return Ok(None),
            Decoded::Reject(record) => return Ok(Some(record)),
            Decoded::Run(request) => request,
            Decoded::Replace(command) => {
                return self.replace(command, input, replies).await.map(Some);
            }
        };
        let request = match request.into_extension_command(&self.session) {
            Ok(command) => return self.replace(command, input, replies).await.map(Some),
            Err(request) => request,
        };
        // Only queries can safely wait for stdout capacity: no running
        // command needs us to read a later cancellation in that case.
        let query = request.is_query();
        if query && self.queries.len() == MAX_IN_FLIGHT && self.pending.is_empty() {
            self.queries.next().await.transpose()?;
        }
        let reserve = if self.pending.len() + self.queries.len() - self.reserved.len()
            < MAX_IN_FLIGHT
        {
            None
        } else if let Some(kind) = request.control().filter(|kind| self.reserved.insert(*kind)) {
            Some(kind)
        } else {
            return Ok(Some(request.busy()?));
        };
        let work = request.dispatch(Arc::clone(&self.session), replies.clone());
        if query {
            self.queries.push(work.boxed());
        } else {
            self.pending.push(work.map_ok(move |()| reserve).boxed());
        }
        Ok(None)
    }

    // Finish decoding this bounded read, including its controls, but
    // never read another batch on overload.
    async fn drain_buffered<R: AsyncRead + Unpin>(
        &mut self,
        input: &mut RpcInput<R>,
        replies: &mut Replies,
    ) -> Result<Vec<Output>, RpcError> {
        let mut overflow = Vec::new();
        while let Some(reply) = input.overflow.pop_front() {
            match replies.output.try_send(reply) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Closed(_)) => return Err(RpcError::Closed),
                Err(mpsc::error::TrySendError::Full(reply)) => overflow.push(reply),
            }
        }
        while let Some(decoded) = input.buffered.pop_front() {
            if self.stop.is_none() {
                break;
            }
            let Some(record) = self.admit(decoded, input, replies).await? else {
                continue;
            };
            match replies.output.try_send(Output::Reply(record)) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Closed(_)) => return Err(RpcError::Closed),
                Err(mpsc::error::TrySendError::Full(reply)) => overflow.push(reply),
            }
        }
        Ok(overflow)
    }

    async fn serve<R: AsyncRead + Unpin>(
        &mut self,
        input: &mut RpcInput<R>,
        replies: &mut Replies,
    ) -> Result<Vec<Output>, RpcError> {
        loop {
            let overflow = self.drain_buffered(input, replies).await?;
            if self.stop.is_none() || !overflow.is_empty() || input.overloaded {
                return Ok(overflow);
            }
            if input.eof {
                return Ok(overflow);
            }
            tokio::select! {
                biased;
                result = input.read_step(&self.ui, None) => result?,
                Some(result) = self.pending.next() => {
                    let reservation = result?;
                    if let Some(kind) = reservation { self.reserved.remove(&kind); }
                }
                Some(result) = self.queries.next() => result?,
            }
        }
    }

    async fn drive<R: AsyncRead + Unpin>(
        &mut self,
        input: &mut RpcInput<R>,
        ui_out: UiOutbound,
        writer: &mut StdoutWriter,
        shutdown: &mut watch::Receiver<Option<ShutdownSignal>>,
        mut refresh: Option<InlineRefresh>,
        report: &mut impl FnMut(&str),
    ) -> Result<Option<u8>, RpcError> {
        let (output, requests) = mpsc::channel(MAX_IN_FLIGHT);
        let closing = self.stop.as_ref().ok_or(RpcError::Closed)?.subscribe();
        let mut replies = Replies {
            output,
            closing: closing.clone(),
        };
        let mut forward = Forwarder {
            events: self.session.subscribe(),
            requests,
            ui: ui_out,
            ui_open: true,
            reply: None,
            backlog: 0,
            retrying: false,
            acknowledgement: None,
            session: Arc::clone(&self.session),
            closing,
        };
        // Poll handlers, admission, and optional startup catalog refresh under
        // one owner without spawning a background task. Pin all three
        // long-lived futures outside the loop so partial-line buffers and
        // in-progress replacements survive refresh completion or timeout.
        let diag_tx = replies.output.clone();
        let (stopped, timeout_unreported) = {
            let mut timeout_unreported = false;
            let mut shutdown_fut = std::pin::pin!(shutdown.changed());
            let mut forward_fut = std::pin::pin!(forward.run(writer, report));
            let mut serve_fut = std::pin::pin!(self.serve(input, &mut replies));
            let stopped = loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_fut => break Ok(None),
                    result = &mut forward_fut => break result.and(Err(RpcError::Closed)),
                    result = &mut serve_fut => break result.map(Some),
                    outcome = poll_inline_refresh(&mut refresh), if refresh.is_some() => {
                        refresh = None;
                        if outcome == RefreshOutcome::TimedOut
                            && diag_tx
                                .try_send(Output::Diagnostic(CATALOG_REFRESH_TIMEOUT_MESSAGE.to_owned()))
                                .is_err()
                        {
                            timeout_unreported = true;
                        }
                    }
                }
            };
            (stopped, timeout_unreported)
        };
        drop(refresh);
        drop(diag_tx);
        if timeout_unreported {
            report(CATALOG_REFRESH_TIMEOUT_MESSAGE);
        }
        self.refresh = None;
        self.ui.close();
        forward.events.close();
        let failed = self.stop.take().is_none();
        self.session.abort_bash();
        let Some(overflow) = stopped? else {
            return Ok(None);
        };
        let overloaded = !overflow.is_empty() || input.overloaded;
        let finish = async move {
            for reply in overflow {
                replies
                    .output
                    .send(reply)
                    .await
                    .map_err(|_| RpcError::Closed)?;
            }
            drop(replies);
            Ok(())
        };
        tokio::try_join!(finish, self.settle(), forward.run(writer, report))?;
        if overloaded {
            Err(RpcError::Overloaded)
        } else {
            Ok(Some(u8::from(failed)))
        }
    }

    async fn settle(&mut self) -> Result<(), RpcError> {
        while let Some(result) = self.pending.next().await {
            result?;
        }
        while let Some(result) = self.queries.next().await {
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
    ui: UiOutbound,
    ui_open: bool,
    reply: Option<Output>,
    backlog: usize,
    retrying: bool,
    acknowledgement: Option<watch::Sender<StartPhase>>,
    closing: watch::Receiver<()>,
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
                && self.live()
            {
                ready.send_replace(StartPhase::Written);
            }
            if self.backlog > 0 || self.awaiting_retry_end() {
                let event = self.events.next().await.ok_or(RpcError::Closed)?;
                self.backlog = self.backlog.saturating_sub(1);
                self.submit_event(writer, &event, report)?;
            } else if let Some(reply) = self.reply.take() {
                self.submit(reply, writer, report)?;
            } else {
                tokio::select! {
                    biased;
                    frame = self.ui.recv(), if self.ui_open => {
                        if let Some(frame) = frame {
                            writer.submit_drained(frame)?;
                        } else {
                            self.ui_open = false;
                        }
                    }
                    request = self.requests.recv() => {
                        self.reply = request;
                        self.backlog = self.events.size_hint().0;
                        if self.reply.is_none() && self.backlog == 0 {
                            while let Some(frame) = self.ui.try_recv() {
                                writer.drain().await?;
                                writer.submit_drained(frame)?;
                            }
                            return Ok(());
                        }
                    }
                    Some(event) = self.events.next() => {
                        self.submit_event(writer, &event, report)?;
                    }
                }
            }
        }
    }

    fn live(&self) -> bool {
        matches!(self.closing.has_changed(), Ok(false))
    }

    // pi replies between auto_retry_end and agent_settled. Only order the
    // reply here: a blocked writer must never delay the cancellation itself.
    fn awaiting_retry_end(&self) -> bool {
        self.retrying && self.live() && matches!(self.reply, Some(Output::RetryCancelled(_)))
    }

    fn submit_event(
        &mut self,
        writer: &mut StdoutWriter,
        event: &SessionEvent,
        report: &mut impl FnMut(&str),
    ) -> Result<(), RpcError> {
        match event {
            SessionEvent::AutoRetryStart { .. } => self.retrying = true,
            SessionEvent::AutoRetryEnd { .. } => {
                // A stalled writer can put the entire retry and settlement
                // in the queued prefix before we even see the start event.
                if self.awaiting_retry_end() {
                    self.backlog = 0;
                }
                self.retrying = false;
            }
            SessionEvent::AgentSettled { .. } => report_history_failure(&self.session, report),
            _ => {}
        }
        writer.submit_drained(JsonlEncoder::encode(&crate::to_json_event(event)?)?)?;
        Ok(())
    }

    fn submit(
        &mut self,
        reply: Output,
        writer: &mut StdoutWriter,
        report: &mut impl FnMut(&str),
    ) -> Result<(), RpcError> {
        report_history_failure(&self.session, report);
        match reply {
            Output::Reply(record) | Output::RetryCancelled(record) => {
                writer.submit_drained(record)?;
            }
            Output::Start(id, ready) => {
                let live = self.live();
                writer.submit_drained(crate::protocol::start_response(id.as_deref(), live)?)?;
                if live {
                    ready.send_replace(StartPhase::Submitted);
                    self.acknowledgement = Some(ready);
                }
            }
            Output::Diagnostic(message) => report(&message),
            Output::Bind {
                session,
                closing,
                diagnostics,
                ready,
            } => {
                // The old writer is joined and the fixed prefix drained. Drop
                // that route before acknowledging the new subscription.
                self.events = session.subscribe();
                self.session = session;
                self.closing = closing;
                self.retrying = false;
                for diagnostic in diagnostics {
                    report(&diagnostic.to_string());
                }
                ready.send(()).map_err(|()| RpcError::Runtime)?;
            }
        }
        Ok(())
    }
}

fn report_history_failure(session: &AgentSession, report: &mut impl FnMut(&str)) {
    let (prompt, shells) = session.take_history_failures();
    if let Some(error) = prompt {
        report(&format!("Prompt failed after startup: {error}"));
    }
    match shells {
        0 => {}
        1 => report("Shell completed but session persistence failed"),
        count => report(&format!(
            "{count} shells completed but session persistence failed"
        )),
    }
}

/// Whether RPC startup may refresh dynamic provider catalogs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CatalogStartup {
    /// Use the host's local registry only.
    RestoreOnly,
    /// Refresh inline inside the RPC loop with pi's 15-second budget.
    Refresh,
}

const CATALOG_REFRESH_TIMEOUT_MESSAGE: &str = "Model catalog refresh timed out";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RefreshOutcome {
    Done,
    TimedOut,
    Cancelled,
}

struct InlineRefresh {
    token: CancellationToken,
    future: BoxFuture<'static, ModelsRefreshResult>,
    deadline: std::pin::Pin<Box<tokio::time::Sleep>>,
}

fn start_inline_refresh(session: &AgentSession) -> (tokio_util::sync::DropGuard, InlineRefresh) {
    let models = Arc::clone(session.models());
    let token = CancellationToken::new();
    let cancel = token.clone().drop_guard();
    let refresh_token = token.clone();
    let future = Box::pin(async move {
        let mut options = ModelsRefreshOptions::default();
        options.signal = Some(refresh_token);
        models.refresh(options).await
    });
    let deadline = Box::pin(tokio::time::sleep(std::time::Duration::from_secs(15)));
    (
        cancel,
        InlineRefresh {
            token,
            future,
            deadline,
        },
    )
}

async fn poll_inline_refresh(refresh: &mut Option<InlineRefresh>) -> RefreshOutcome {
    let Some(state) = refresh.as_mut() else {
        return std::future::pending().await;
    };
    tokio::select! {
        biased;
        () = state.token.cancelled() => RefreshOutcome::Cancelled,
        _ = &mut state.future => RefreshOutcome::Done,
        () = &mut state.deadline => {
            state.token.cancel();
            RefreshOutcome::TimedOut
        }
    }
}

/// The live part of a prepared host result: outcomes that produce output
/// once startup failure and pre-start signals have been resolved.
#[derive(Debug)]
enum Service {
    /// A complete listing, including its final newline.
    Listing(String),
    /// A live session, ready to accept requests.
    Session(AgentSessionRuntime, CatalogStartup),
}

/// A prepared host result. Only a session transfers disposal to the RPC loop.
#[derive(Debug)]
pub enum Startup {
    /// A live session, ready to accept requests.
    Session(AgentSessionRuntime, CatalogStartup),
    /// Startup failed and the caller already reported the diagnostic.
    Failure,
    /// A complete listing, including its final newline.
    Listing(String),
}

async fn dispose_after_startup_error(startup: impl Future<Output = Startup>) {
    if let Startup::Session(runtime, _) = startup.await {
        runtime.dispose().await;
    }
}

async fn drive_startup<F, R>(
    startup: F,
    ui_host: &RpcUiHost,
    ui_out: &mut UiOutbound,
    input: &mut RpcInput<R>,
    writer: &mut LazyWriter,
    shutdown: &mut watch::Receiver<Option<ShutdownSignal>>,
    handle: &tokio::runtime::Handle,
) -> Result<Startup, RpcError>
where
    F: Future<Output = Startup>,
    R: AsyncRead + Unpin,
{
    let mut startup_fut = std::pin::pin!(startup);
    let mut shutdown_seen = shutdown.borrow().is_some();
    if shutdown_seen {
        ui_host.close();
    }
    loop {
        tokio::select! {
            biased;
            result = &mut startup_fut => return Ok(result),
            Ok(()) = shutdown.changed(), if !shutdown_seen => {
                shutdown_seen = true;
                ui_host.close();
            }
            drain = writer.drain(), if writer.has_pending() => {
                if let Err(err) = drain {
                    ui_host.close();
                    dispose_after_startup_error(startup_fut).await;
                    return Err(RpcError::Write(err));
                }
            }
            Some(frame) = ui_out.recv(), if !writer.has_pending() => {
                let started = match writer.ensure_started(handle) {
                    Ok(started) => started,
                    Err(err) => {
                        ui_host.close();
                        dispose_after_startup_error(startup_fut).await;
                        return Err(err);
                    }
                };
                if let Err(err) = started.submit_drained(frame) {
                    ui_host.close();
                    dispose_after_startup_error(startup_fut).await;
                    return Err(RpcError::Write(err));
                }
            }
            read = input.read_step(ui_host, Some(MAX_IN_FLIGHT)), if !input.eof && !input.overloaded => {
                if let Err(err) = read {
                    ui_host.close();
                    dispose_after_startup_error(startup_fut).await;
                    return Err(err);
                }
            }
        }
    }
}

struct RpcContext<R> {
    input: RpcInput<R>,
    writer: LazyWriter,
    ui_host: RpcUiHost,
    ui_out: UiOutbound,
    shutdown: watch::Receiver<Option<ShutdownSignal>>,
    handle: tokio::runtime::Handle,
}

async fn run_started<R: AsyncRead + Unpin>(
    started: Startup,
    ctx: RpcContext<R>,
    report: &mut impl FnMut(&str),
) -> Result<u8, RpcError> {
    let RpcContext {
        mut input,
        mut writer,
        ui_host,
        ui_out,
        mut shutdown,
        handle,
    } = ctx;
    let pending = *shutdown.borrow();
    if let Some(signal) = pending {
        ui_host.close();
        if let Startup::Session(runtime, _) = started {
            runtime.dispose().await;
        }
        if signal != ShutdownSignal::Term {
            writer.finish_if_started().await?;
        }
        return Ok(signal.code());
    }
    let service = match started {
        Startup::Failure => {
            ui_host.close();
            writer.finish_if_started().await?;
            return Ok(1);
        }
        Startup::Listing(text) => Service::Listing(text),
        Startup::Session(runtime, refresh) => Service::Session(runtime, refresh),
    };
    let mut active_writer = match writer.ensure_started(&handle) {
        Ok(_) => writer.writer.take().ok_or(RpcError::Closed)?,
        Err(error) => {
            ui_host.close();
            if let Service::Session(runtime, _) = service {
                runtime.dispose().await;
            }
            return Err(error);
        }
    };
    let service_result = match service {
        Service::Listing(text) => {
            ui_host.close();
            active_writer.write(text).await?;
            active_writer.drain().await?;
            None
        }
        Service::Session(runtime, refresh) => {
            let (cancel, inline_refresh) = (refresh == CatalogStartup::Refresh)
                .then(|| start_inline_refresh(runtime.session()))
                .unzip();
            let mut live = Dispatcher {
                session: Arc::clone(runtime.session()),
                owner: Owner::start(runtime, handle.clone())?,
                ui: ui_host,
                stop: Some(watch::channel(()).0),
                refresh: cancel,
                pending: FuturesUnordered::new(),
                queries: FuturesUnordered::new(),
                reserved: HashSet::new(),
            };
            let stopped = live
                .drive(
                    &mut input,
                    ui_out,
                    &mut active_writer,
                    &mut shutdown,
                    inline_refresh,
                    report,
                )
                .await;
            // EOF already drained queries. After a signal or pipe failure
            // no reply can be delivered; don't wait on credential probes.
            live.queries.clear();
            // A shell still owns its cancellation, recording and token cleanup.
            let settled = live.settle().await;
            live.owner.dispose().await?;
            report_history_failure(&live.session, report);
            stopped.and_then(|code| settled.map(|()| code)).transpose()
        }
    };
    drop(input);
    // EOF owns the outcome once service stops, even if disposal sees one signal.
    if service_result.is_some() || *shutdown.borrow() != Some(ShutdownSignal::Term) {
        active_writer.finish().await?;
    }
    service_result.unwrap_or_else(|| Ok(shutdown.borrow().map_or(0, ShutdownSignal::code)))
}

/// Run RPC through startup, service and disposal, returning a process status.
///
/// Supply a Tokio handle, a diagnostic callback and a signal stream connected
/// to host cleanup. Startup receives an [`ExtensionUi`] wired to the live RPC
/// streams and must yield so the loop can observe signals and route dialog
/// responses. The CLI offloads blocking work to Tokio and exits with the
/// returned status. On Unix it connects the stream to the scoped command runner
/// in `HostOptions`.
///
/// A queued signal takes priority over [`Startup`], even if it arrives during
/// the final startup poll. The loop disposes a late session without accepting
/// requests, discards a late listing and preserves the signal status on late
/// failure. Neither a startup failure nor an already queued signal starts
/// the stdout writer or flushes the sink unless startup already emitted an
/// extension UI request. Without a signal, startup failure returns 1.
///
/// Session replacements serialize admission. Validation errors leave the
/// current route live. After retirement the outgoing events drain before the
/// new subscription is acknowledged. A factory failure after retirement
/// sends one error response and returns 1 without admitting another command.
///
/// If the reply queue cannot accept another rejection, service stops
/// after the current read, cancels live work, drains and returns 1.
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
pub async fn run_rpc_mode<F>(
    startup: impl FnOnce(Arc<dyn ExtensionUi>) -> F,
    executor: Arc<LocalExecutor>,
    handle: tokio::runtime::Handle,
    input: impl AsyncRead + Unpin,
    output: Box<dyn Write + Send>,
    signals: impl Stream<Item = ShutdownSignal> + Unpin,
    mut report: impl FnMut(&str),
) -> u8
where
    F: Future<Output = Startup>,
{
    let mut signals = signals.fuse().inspect(|_| executor.kill_all());
    let (stop, mut shutdown) = watch::channel(None);
    let mut repeated = std::pin::pin!(
        async {
            stop.send_replace(Some(signals.next().await?));
            signals.next().await
        }
        .fuse()
    );
    let (ui_host, mut ui_out, ui) = create_ui_bridge();
    let mut input = RpcInput::new(input);
    let mut writer = LazyWriter::new(output);
    // A signal can arrive inside the poll that produces the startup result.
    // Give the same signal owner priority again before committing that result.
    let started = tokio::select! {
        biased;
        Some(signal) = &mut repeated => {
            ui_host.close();
            return signal.code();
        }
        result = drive_startup(
            startup(ui),
            &ui_host,
            &mut ui_out,
            &mut input,
            &mut writer,
            &mut shutdown,
            &handle,
        ) => result,
    };
    let close_on_err = ui_host.clone();
    let run = async {
        let started = started?;
        run_started(
            started,
            RpcContext {
                input,
                writer,
                ui_host,
                ui_out,
                shutdown,
                handle,
            },
            &mut report,
        )
        .await
    };
    let code = tokio::select! {
        biased;
        Some(signal) = repeated => {
            close_on_err.close();
            return signal.code();
        }
        result = run => match result {
            Ok(code) => code,
            Err(error) => {
                close_on_err.close();
                report(&error.to_string());
                1
            }
        }
    };
    executor.kill_all();
    code
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    struct Served {
        code: u8,
        captured: crate::testutil::Captured,
        diagnostics: Vec<String>,
    }

    async fn serve(
        startup: Startup,
        signals: impl Stream<Item = ShutdownSignal> + Unpin,
        executor: Arc<LocalExecutor>,
    ) -> Served {
        let (output, captured) = crate::testutil::Capture::new();
        let mut diagnostics = Vec::new();
        let code = tokio::time::timeout(
            Duration::from_secs(10),
            run_rpc_mode(
                |_| async move { startup },
                executor,
                tokio::runtime::Handle::current(),
                tokio::io::empty(),
                Box::new(output),
                signals,
                |message| diagnostics.push(message.to_owned()),
            ),
        )
        .await
        .expect("rpc loop completed");
        Served {
            code,
            captured,
            diagnostics,
        }
    }

    fn no_writer_thread(captured: &crate::testutil::Captured) {
        assert_ne!(
            captured.drop_thread().expect("output sink released"),
            "ovo-stdout",
            "the writer thread must not have taken the output sink"
        );
    }

    // A live handoff is the control: the listing reaches the wire and the
    // output sink is dropped on the writer thread, proving the drop site is
    // observable. Failure and pre-signaled handoffs produce no output, so no
    // ovo-stdout thread may be spawned for them.
    #[test]
    fn startup_failure_and_prestart_signal_skip_stdout_thread() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let control = serve(
                Startup::Listing("models\n".to_owned()),
                futures::stream::empty(),
                Arc::new(LocalExecutor::new()),
            )
            .await;
            assert_eq!(control.code, 0);
            assert_eq!(control.diagnostics, Vec::<String>::new());
            assert_eq!(control.captured.text(), "models\n");
            assert_eq!(
                control.captured.drop_thread().as_deref(),
                Some("ovo-stdout")
            );

            let failure = serve(
                Startup::Failure,
                futures::stream::empty(),
                Arc::new(LocalExecutor::new()),
            )
            .await;
            assert_eq!(failure.code, 1);
            assert_eq!(failure.diagnostics, Vec::<String>::new());
            assert_eq!(failure.captured.text(), "");
            no_writer_thread(&failure.captured);

            let signaled_failure = serve(
                Startup::Failure,
                futures::stream::iter([ShutdownSignal::Term]),
                Arc::new(LocalExecutor::new()),
            )
            .await;
            assert_eq!(signaled_failure.code, 143);
            assert_eq!(signaled_failure.captured.text(), "");
            no_writer_thread(&signaled_failure.captured);

            let late_listing = serve(
                Startup::Listing("late\n".to_owned()),
                futures::stream::iter([ShutdownSignal::Hup]),
                Arc::new(LocalExecutor::new()),
            )
            .await;
            assert_eq!(late_listing.code, 129);
            assert_eq!(late_listing.captured.text(), "");
            no_writer_thread(&late_listing.captured);

            let temp = tempfile::tempdir().expect("tempdir");
            let cwd = temp.path().join("work");
            std::fs::create_dir_all(&cwd).expect("cwd");
            let executor = Arc::new(LocalExecutor::new());
            let faux = ovo_testkit::faux::faux_provider(ovo_testkit::faux::FauxOptions::default())
                .expect("faux");
            let agent_runtime = crate::testutil::test_runtime(&cwd, &faux, &executor).await;
            let probe = Arc::clone(agent_runtime.session());
            // Killing tracked children is structurally guaranteed here: the
            // pre-existing signal only exists because the inspected stream
            // already yielded it, and every yield runs executor.kill_all.
            let signaled_session = serve(
                Startup::Session(agent_runtime, CatalogStartup::RestoreOnly),
                futures::stream::iter([ShutdownSignal::Hup]),
                Arc::clone(&executor),
            )
            .await;
            assert_eq!(signaled_session.code, 129);
            assert_eq!(signaled_session.captured.text(), "");
            no_writer_thread(&signaled_session.captured);
            probe
                .read_session(|_| ())
                .await
                .expect_err("the handed-off session is disposed");
        });
    }
}
