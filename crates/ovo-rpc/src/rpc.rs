//! LF-delimited RPC over a single session and pair of byte streams.

use std::io::Write;
use std::sync::Arc;

use futures::{Stream, StreamExt as _};
use ovo_harness::{AgentSession, AgentSessionRuntime};
use ovo_tools::LocalExecutor;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::task::JoinSet;

use crate::jsonl::{JsonlEncoder, JsonlLines};
use crate::output::{StdoutWriteError, StdoutWriter};
use crate::protocol::{RpcCommand, RpcResponse, RpcSessionState};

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
    pending: JoinSet<Result<Option<String>, RpcError>>,
}

async fn dispatch(session: &AgentSession, line: &str) -> Result<Option<String>, RpcError> {
    let value = ovo_ai::json::from_str(line);
    let command = value
        .as_ref()
        .map_err(ToString::to_string)
        .and_then(|value| RpcCommand::parse(value).map_err(String::from));
    let state;
    let response = match command {
        Ok(RpcCommand::ExtensionUiResponse) => return Ok(None),
        Ok(RpcCommand::GetState(id)) => {
            state = RpcSessionState::read(session).await;
            RpcResponse::State { id, data: &state }
        }
        Ok(RpcCommand::Unknown { id, name }) => RpcResponse::Failure {
            id,
            command: name,
            error: format!("Unknown command: {name}"),
        },
        Err(detail) => RpcResponse::Failure {
            id: None,
            command: "parse",
            error: format!("Failed to parse command: {detail}"),
        },
    };
    Ok(Some(JsonlEncoder::encode(&response)?))
}

impl Dispatcher {
    fn start(&mut self, line: String) {
        let session = Arc::clone(self.runtime.session());
        self.pending
            .spawn_on(async move { dispatch(&session, &line).await }, &self.handle);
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
            self.start(line);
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
                self.start(line);
                if self.pending.len() == 256
                    && let Some(result) = self.pending.join_next().await
                {
                    self.emit(result??).await?;
                }
            }
        }
    }
}

/// Run a session until EOF, a signal or an I/O failure. The caller owns
/// process exit and must allow blocked stdio to be abandoned on termination.
pub async fn run_rpc_mode(
    runtime: AgentSessionRuntime,
    executor: Arc<LocalExecutor>,
    handle: tokio::runtime::Handle,
    mut input: impl AsyncRead + Unpin,
    output: Box<dyn Write + Send>,
    signals: impl Stream<Item = ShutdownSignal> + Unpin,
    report: impl Fn(&str),
) -> u8 {
    let mut dispatcher = Dispatcher {
        runtime,
        writer: StdoutWriter::spawn(output, &handle),
        handle,
        pending: JoinSet::new(),
    };
    let mut signals = signals.fuse().inspect(|_| executor.kill_all());
    let (initiator, tail) = tokio::select! {
        biased;
        Some(signal) = signals.next() => (Some(signal), Ok(None)),
        result = dispatcher.serve(&mut input) => (None, result),
    };
    let cleanup = async {
        let result = match tail {
            Ok(tail) if initiator.is_none() => dispatcher.finish(tail).await,
            Ok(_) => Ok(()),
            Err(error) => Err(error),
        };
        dispatcher.pending.shutdown().await;
        dispatcher.runtime.dispose().await;
        drop(input);
        if initiator != Some(ShutdownSignal::Term) {
            dispatcher.writer.finish().await?;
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
        Some(signal) = repeated => return signal.code(),
        result = cleanup => match result {
            Ok(()) => initiator.map_or(0, ShutdownSignal::code),
            Err(error) => {
                report(&error.to_string());
                1
            }
        }
    };
    executor.kill_all();
    code
}
