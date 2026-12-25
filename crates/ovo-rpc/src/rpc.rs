//! LF-delimited RPC over a single session and pair of byte streams.

use std::io::Write;
use std::sync::Arc;

use futures::{Stream, StreamExt as _};
use ovo_harness::AgentSessionRuntime;
use ovo_tools::LocalExecutor;
use tokio::io::{AsyncRead, AsyncReadExt as _};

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
    #[error(transparent)]
    Encode(#[from] ovo_ai::json::JsonError),
    #[error(transparent)]
    Write(#[from] StdoutWriteError),
}

struct Dispatcher {
    runtime: AgentSessionRuntime,
    writer: StdoutWriter,
}

impl Dispatcher {
    async fn dispatch(&mut self, line: &str) -> Result<(), RpcError> {
        let value = ovo_ai::json::from_str(line);
        let command = value
            .as_ref()
            .map_err(ToString::to_string)
            .and_then(|value| RpcCommand::parse(value).map_err(String::from));
        let state;
        let response = match command {
            Ok(RpcCommand::ExtensionUiResponse) => return Ok(()),
            Ok(RpcCommand::GetState(id)) => {
                state = RpcSessionState::read(self.runtime.session()).await;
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
        self.writer.write(JsonlEncoder::encode(&response)?).await?;
        Ok(())
    }

    async fn serve(
        &mut self,
        input: &mut (impl AsyncRead + Unpin),
    ) -> Result<Option<String>, RpcError> {
        let mut lines = JsonlLines::default();
        let mut bytes = [0; 8192];
        loop {
            let count = input.read(&mut bytes).await?;
            if count == 0 {
                return Ok(lines.finish());
            }
            for line in lines.push(bytes.split_at(count).0) {
                self.dispatch(&line).await?;
                self.writer.drain().await?;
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
    };
    let mut signals = signals.fuse().inspect(|_| executor.kill_all());
    let (initiator, tail) = tokio::select! {
        biased;
        Some(signal) = signals.next() => (Some(signal), Ok(None)),
        result = dispatcher.serve(&mut input) => (None, result),
    };
    let cleanup = async {
        let result = match tail {
            Ok(Some(line)) => dispatcher.dispatch(&line).await,
            Ok(None) => Ok(()),
            Err(error) => Err(error),
        };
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
