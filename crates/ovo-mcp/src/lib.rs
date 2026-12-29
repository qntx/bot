//! Stateful MCP clients. The caller supplies a session's policy-bound executor;
//! constructing a handle neither resolves configuration expressions nor starts a child.

mod stdio;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_ai::auth::env::Env;
use ovo_config::AgentDir;
use ovo_config::mcp::McpServer;
use ovo_tools::Executor;
use rmcp::model::{ListToolsRequest, ListToolsResult, PaginatedRequestParams, Tool};
use tokio::runtime::Handle;
use tokio::sync::Semaphore;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::stdio::{Generation, LIMIT, Program};

/// Session context shared by connections created for the same workspace.
pub struct McpHost {
    /// Absolute session directory and advertised root.
    pub cwd: PathBuf,
    /// Home directory for tilde expansion.
    pub home: PathBuf,
    /// Session executor, including any sandbox restrictions.
    pub executor: Arc<dyn Executor>,
    /// Source of configuration variables.
    pub env: Arc<dyn Env>,
    /// Owner of process and transport tasks.
    pub runtime: Handle,
    /// User configuration directory.
    pub agent: AgentDir,
    /// Whether definitions from this project are authorized.
    pub trusted: bool,
}

impl std::fmt::Debug for McpHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpHost")
            .field("trusted", &self.trusted)
            .finish_non_exhaustive()
    }
}

/// Observable state of a single configured server.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectionState {
    /// Starting or initializing the process.
    Connecting,
    /// Ready for requests.
    Connected,
    /// Not started, or the previous generation ended.
    Disconnected,
    /// The server requires authorization.
    NeedsAuth,
    /// Permanently shut down.
    Closed,
}

/// Failures deliberately omit server text, command lines and credentials.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum McpError {
    /// Unsupported, unauthorized or unresolved definition.
    #[error("check the MCP server configuration and project trust")]
    Config,
    /// Launch failed or the server disconnected.
    #[error("MCP transport unavailable")]
    Transport,
    /// Invalid frame, result, or explicit RPC rejection.
    #[error("MCP protocol error")]
    Protocol,
    /// Request idle timeout or overall deadline.
    #[error("MCP operation timed out")]
    Timeout,
    /// Cancelled before any uncertain tool dispatch.
    #[error("MCP operation cancelled")]
    Cancelled,
    /// All outstanding request slots are occupied.
    #[error("MCP server busy; wait for a request to finish")]
    Busy,
    /// Close is terminal.
    #[error("MCP connection closed")]
    Closed,
    /// Dispatch occurred without a conclusive reply. Never replay automatically.
    #[error("outcome unknown for MCP request {request_id}; verify effects before retrying")]
    OutcomeUnknown {
        /// Wire identifier of the original request.
        request_id: u64,
    },
}

/// A reusable handle for one approved server. Concurrent callers share its child.
pub struct McpConnection {
    program: Arc<Program>,
    current: Mutex<Option<Arc<Generation>>>,
    closed: CancellationToken,
    slots: Semaphore,
}

impl std::fmt::Debug for McpConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpConnection")
            .field("state", &self.state())
            .finish_non_exhaustive()
    }
}

impl McpConnection {
    /// Validate without I/O. The first operation starts the program.
    ///
    /// # Errors
    /// Returns [`McpError::Config`] for an invalid or unauthorized definition.
    pub fn new(host: Arc<McpHost>, server: McpServer) -> Result<Self, McpError> {
        Ok(Self {
            program: Arc::new(Program::new(host, server)?),
            current: Mutex::new(None),
            closed: CancellationToken::new(),
            slots: Semaphore::new(32),
        })
    }

    /// Observe the connection without triggering an opening.
    #[must_use]
    pub fn state(&self) -> ConnectionState {
        if self.closed.is_cancelled() {
            return ConnectionState::Closed;
        }
        self.current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(ConnectionState::Disconnected, |generation| {
                generation.state()
            })
    }

    fn generation(&self) -> Result<Arc<Generation>, McpError> {
        let mut slot = self
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.closed.is_cancelled() {
            return Err(McpError::Closed);
        }
        if slot
            .as_ref()
            .is_none_or(|current| current.done.is_cancelled())
        {
            *slot = Some(Generation::start(
                Arc::clone(&self.program),
                self.closed.child_token(),
            ));
        }
        slot.as_ref().cloned().ok_or(McpError::Closed)
    }

    async fn ready(
        &self,
        signal: &CancellationToken,
        until: Instant,
    ) -> Result<Arc<Generation>, McpError> {
        loop {
            if signal.is_cancelled() {
                return Err(McpError::Cancelled);
            }
            let generation = self.generation()?;
            if !generation.stop.is_cancelled() {
                generation.wait(signal, until).await?;
                return Ok(generation);
            }
            // A replacement cannot start until the previous process has been reaped.
            tokio::select! {
                () = self.closed.cancelled() => return Err(McpError::Closed),
                () = signal.cancelled() => return Err(McpError::Cancelled),
                () = tokio::time::sleep_until(until) => return Err(McpError::Timeout),
                () = generation.done.cancelled() => {}
            }
        }
    }

    /// Initialize if disconnected. Failures leave the handle available to reconnect.
    ///
    /// # Errors
    /// Returns the opening, cancellation or handshake failure.
    pub async fn connect(&self, signal: CancellationToken) -> Result<(), McpError> {
        self.ready(&signal, self.program.deadline()?)
            .await
            .map(drop)
    }

    /// Fetch all pages on the same generation, subject to one overall deadline.
    ///
    /// # Errors
    /// Returns a request failure or [`McpError::Protocol`] for a cursor cycle or oversized list.
    pub async fn list_tools(&self, signal: CancellationToken) -> Result<Vec<Tool>, McpError> {
        let _slot = self.slots.try_acquire().map_err(|_| McpError::Busy)?;
        let until = self.program.deadline()?;
        let generation = self.ready(&signal, until).await?;
        let mut cursor = None;
        let mut seen = HashSet::new();
        let mut tools = Vec::new();
        let mut remaining = LIMIT;
        loop {
            let params = PaginatedRequestParams::default().with_cursor(cursor);
            let result = generation
                .request(ListToolsRequest::with_param(params).into(), &signal, until)
                .await?;
            let size = ovo_ai::json::to_vec(&result)
                .map_err(|_| McpError::Protocol)?
                .len();
            remaining = remaining.checked_sub(size).ok_or(McpError::Protocol)?;
            let page: ListToolsResult =
                serde_json::from_value(result).map_err(|_| McpError::Protocol)?;
            tools.extend(page.tools);
            let Some(next) = page.next_cursor else {
                return Ok(tools);
            };
            if !seen.insert(next.clone()) {
                return Err(McpError::Protocol);
            }
            cursor = Some(next);
        }
    }

    /// Cancel all requests and wait for process cleanup. Safe to call repeatedly.
    ///
    /// # Errors
    /// Returns a transport failure if shutdown fails.
    pub async fn close(&self) -> Result<(), McpError> {
        self.closed.cancel();
        let current = self
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(generation) = current {
            generation.done.cancelled().await;
        }
        Ok(())
    }
}

impl Drop for McpConnection {
    fn drop(&mut self) {
        self.closed.cancel();
    }
}

fn deadline(duration: Duration) -> Result<Instant, McpError> {
    Instant::now().checked_add(duration).ok_or(McpError::Config)
}
