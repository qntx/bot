// Ported from earendil-works/pi packages/coding-agent/src/extensions/mcp/runtime.ts (MIT).
// Ported from earendil-works/pi packages/mcp/src/client.ts (MIT).
// Ported from earendil-works/pi packages/mcp/src/transports/stdio.ts (MIT).
//! Policy-bound launch, newline framing and generation-local RPC routing.
#![expect(
    deprecated,
    reason = "pi's stateful 2025-11-25 protocol requires session roots, deprecated by rmcp for later revisions"
)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures::future::{BoxFuture, Shared};
use futures::{FutureExt as _, StreamExt as _};
use ovo_ai::auth::config_value::{CommandCache, CommandRunner, resolve_config_value};
use ovo_config::mcp::{McpProtocol, McpServer, McpTransport};
use ovo_tools::{ExecCommand, ExecEvent, ExecPolicy, ExecRequest, ExecRun, StdioRun};
use rmcp::model::{
    CallToolResult, ClientCapabilities, ClientJsonRpcMessage, ClientRequest, ClientResult,
    ErrorCode, ErrorData, GetMeta as _, Implementation, InitializeRequest, InitializeRequestParams,
    InitializeResult, InitializedNotification, JsonObject, JsonRpcMessage, ListRootsResult,
    ListToolsResult, ProgressToken, ProtocolVersion, RequestId, Root, ServerNotification,
    ServerRequest,
};
use rmcp::transport::async_rw::{DEFAULT_MAX_LINE_LENGTH, JsonRpcMessageCodec};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{Instant, sleep_until};
use tokio_util::codec::{Decoder as _, Encoder as _, LinesCodec};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::{ConnectionState, McpError, McpHost, deadline};

pub(super) const LIMIT: usize = DEFAULT_MAX_LINE_LENGTH;
type Writer = mpsc::Sender<Bytes>;
type Message = JsonRpcMessage<ServerRequest, JsonObject, ServerNotification>;

// Serde permits positional structs and rmcp accepts omitted content for
// compatibility. Stateful replies require objects and an explicit content array.
fn initialize_result(fields: JsonObject) -> Option<InitializeResult> {
    fields.get("serverInfo")?.as_object()?;
    serde_json::from_value(Value::Object(fields)).ok()
}

pub(super) fn tools_page(fields: JsonObject) -> Option<(ListToolsResult, usize)> {
    let tools = fields.get("tools")?.as_array()?;
    if !tools.iter().all(Value::is_object) || fields.get("nextCursor").is_some_and(Value::is_null) {
        return None;
    }
    let size = ovo_ai::json::to_vec(&fields).ok()?.len();
    let page = serde_json::from_value(Value::Object(fields)).ok()?;
    Some((page, size))
}

pub(super) fn tool_result(fields: JsonObject) -> Option<CallToolResult> {
    fields.get("content")?.as_array()?;
    if fields.get("isError").is_some_and(Value::is_null)
        || fields
            .get("structuredContent")
            .is_some_and(|value| !value.is_object())
    {
        return None;
    }
    serde_json::from_value(Value::Object(fields)).ok()
}

pub(super) struct Program {
    host: Arc<McpHost>,
    command: ExecCommand,
    cwd: PathBuf,
    env: Vec<(String, String)>,
    cache: CommandCache,
    interval: Duration,
    cap: Duration,
    root: Root,
}

impl Program {
    pub(super) fn new(host: Arc<McpHost>, server: McpServer) -> Result<Self, McpError> {
        if !server.enabled
            || server.protocol != McpProtocol::Auto
            || (!host.trusted && (server.project || server.override_path.is_some()))
        {
            return Err(McpError::Config);
        }
        server.validate().map_err(|_| McpError::Config)?;
        let McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } = server.transport
        else {
            return Err(McpError::Config);
        };
        let interval =
            Duration::try_from_secs_f64(server.timeout_seconds).map_err(|_| McpError::Config)?;
        let cap = interval.checked_mul(10).ok_or(McpError::Config)?;
        deadline(cap)?;
        if interval.is_zero()
            || command.trim().is_empty()
            || command.contains('\0')
            || args.iter().any(|arg| arg.contains('\0'))
        {
            return Err(McpError::Config);
        }
        let expand = |path: &Path| match path.strip_prefix("~") {
            Ok(rest) if rest.as_os_str().is_empty() => host.home.clone(),
            Ok(rest) => host.home.join(rest),
            Err(_) => path.to_owned(),
        };
        let command = ExecCommand::Program {
            program: expand(Path::new(&command)),
            args: args
                .iter()
                .map(|arg| {
                    expand(Path::new(arg))
                        .into_os_string()
                        .into_string()
                        .map_err(|_| McpError::Config)
                })
                .collect::<Result<_, _>>()?,
        };
        let cwd = host
            .cwd
            .join(expand(cwd.as_deref().unwrap_or_else(|| Path::new("."))));
        if cwd.as_os_str().as_encoded_bytes().contains(&0) {
            return Err(McpError::Config);
        }
        let env = env
            .into_iter()
            .map(|(key, value)| {
                let Value::String(text) = value else {
                    return Err(McpError::Config);
                };
                if key.is_empty() || key.contains(['=', '\0']) || text.contains('\0') {
                    return Err(McpError::Config);
                }
                Ok((key, text))
            })
            .collect::<Result<_, _>>()?;
        let uri = Url::from_file_path(&host.cwd).map_err(|()| McpError::Config)?;
        let mut root = Root::new(uri.as_str());
        root.name = host
            .cwd
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        Ok(Self {
            host,
            command,
            cwd,
            env,
            cache: CommandCache::default(),
            interval,
            cap,
            root,
        })
    }

    pub(super) fn deadline(&self) -> Result<Instant, McpError> {
        deadline(self.cap)
    }

    async fn open(&self, signal: &CancellationToken) -> Result<StdioRun, McpError> {
        let mut policy = ExecPolicy::new(self.cwd.clone());
        let runner = Runner {
            host: &self.host,
            signal,
        };
        for (key, expression) in &self.env {
            let value =
                resolve_config_value(expression, self.host.env.as_ref(), &runner, &self.cache)
                    .await
                    .filter(|value| !value.contains('\0'))
                    .ok_or(McpError::Config)?;
            policy.env.set.push((key.clone(), value));
        }
        let request = ExecRequest::new(self.command.clone(), policy, signal.clone());
        self.host
            .executor
            .open_stdio(request)
            .await
            .map_err(|_| McpError::Transport)
    }
}

struct Runner<'a> {
    host: &'a McpHost,
    signal: &'a CancellationToken,
}

impl CommandRunner for Runner<'_> {
    fn run(&self, command: &str) -> BoxFuture<'_, Option<String>> {
        // Shell execution merges stderr. Invoke the interpreter as a program
        // so diagnostics can never become part of a resolved credential.
        let command = ExecCommand::Program {
            program: "/bin/sh".into(),
            args: vec!["-c".into(), command.into()],
        };
        let request = ExecRequest::new(
            command,
            ExecPolicy::new(self.host.cwd.clone()),
            self.signal.child_token(),
        );
        Box::pin(expression_stdout(self.host.executor.exec(request)))
    }
}

async fn expression_stdout(mut run: ExecRun) -> Option<String> {
    let mut stdout = Vec::new();
    while let Some(event) = run.next().await {
        match event {
            ExecEvent::Output(bytes) if stdout.len() + bytes.len() <= 1024 * 1024 => {
                stdout.extend(bytes);
            }
            ExecEvent::Stderr(_) => {}
            ExecEvent::Exit(Ok(exit)) if exit.code == Some(0) => {
                let value = std::str::from_utf8(&stdout).ok()?.trim();
                return (!value.is_empty()).then(|| value.to_owned());
            }
            _ => return None,
        }
    }
    None
}

enum Phase {
    Opening,
    Initializing(Writer),
    Ready(Writer),
    Failed(McpError),
}

// Like pi, accept canonical decimal strings echoed by JSON-RPC bridges.
fn local_id(id: &RequestId) -> Option<i64> {
    match id {
        RequestId::Number(number) => Some(*number),
        RequestId::String(text) => text
            .parse::<i64>()
            .ok()
            .filter(|n| n.to_string() == text.as_ref()),
    }
}

struct Pending {
    reply: oneshot::Sender<Result<JsonObject, McpError>>,
    expires: watch::Sender<Instant>,
    until: Instant,
}

pub(super) struct Opening {
    pub(super) generation: Arc<Generation>,
    phase: watch::Receiver<Phase>,
}

impl Opening {
    pub(super) async fn wait(
        mut self,
        signal: &CancellationToken,
        until: Instant,
    ) -> Result<Arc<Generation>, McpError> {
        loop {
            match &*self.phase.borrow_and_update() {
                Phase::Ready(_) => return Ok(self.generation),
                Phase::Failed(error) => return Err(*error),
                _ => {}
            }
            tokio::select! {
                biased;
                _ = self.phase.changed() => {},
                () = signal.cancelled() => return Err(McpError::Cancelled),
                _ = self.generation.done.clone() => return Err(McpError::Transport),
                () = sleep_until(until) => return Err(McpError::Timeout),
            }
        }
    }
}

pub(super) type Cleanup = Shared<BoxFuture<'static, Result<(), McpError>>>;

pub(super) struct Generation {
    phase: watch::Sender<Phase>,
    closed: CancellationToken,
    pub(super) stop: CancellationToken,
    pub(super) done: Cleanup,
    next: AtomicI64,
    pending: Mutex<HashMap<i64, Pending>>,
    interval: Duration,
}

impl Generation {
    pub(super) fn opening(self: &Arc<Self>) -> Opening {
        Opening {
            generation: Arc::clone(self),
            phase: self.phase.subscribe(),
        }
    }

    pub(super) fn start(program: Arc<Program>, closed: CancellationToken) -> Opening {
        let (complete, receiver) = oneshot::channel();
        let generation = Arc::new(Self {
            phase: watch::Sender::new(Phase::Opening),
            stop: closed.child_token(),
            closed,
            done: receiver
                .map(|result| result.unwrap_or(Err(McpError::Transport)))
                .boxed()
                .shared(),
            next: AtomicI64::new(1),
            pending: Mutex::default(),
            interval: program.interval,
        });
        let opening = generation.opening();
        let runtime = program.host.runtime.clone();
        runtime.spawn(async move {
            let cleanup = match generation.open(&program).await {
                Ok((output, until)) => generation.run(output, &program.root, until).await,
                Err(error) => {
                    generation.fail(error);
                    Ok(())
                }
            };
            let _sent = complete.send(cleanup);
        });
        opening
    }

    pub(super) fn state(&self) -> ConnectionState {
        if self.stop.is_cancelled() {
            return ConnectionState::Disconnected;
        }
        match &*self.phase.borrow() {
            Phase::Opening | Phase::Initializing(_) => ConnectionState::Connecting,
            Phase::Ready(_) => ConnectionState::Connected,
            Phase::Failed(_) => ConnectionState::Disconnected,
        }
    }

    fn fail(&self, error: McpError) {
        self.phase.send_replace(Phase::Failed(error));
        self.stop.cancel();
        self.pending().clear();
    }

    fn interruption(&self) -> McpError {
        if let Phase::Failed(error) = *self.phase.borrow() {
            error
        } else if self.closed.is_cancelled() {
            McpError::Closed
        } else {
            McpError::Transport
        }
    }

    fn writer(&self) -> Result<Writer, McpError> {
        match &*self.phase.borrow() {
            Phase::Initializing(writer) | Phase::Ready(writer) => Ok(writer.clone()),
            Phase::Failed(error) => Err(*error),
            Phase::Opening => Err(McpError::Transport),
        }
    }

    async fn open(&self, program: &Program) -> Result<(ExecRun, Instant), McpError> {
        let until = program.deadline()?;
        let idle = deadline(self.interval)?;
        let run = tokio::select! {
            biased;
            () = self.stop.cancelled() => return Err(McpError::Closed),
            () = self.phase.closed() => return Err(McpError::Cancelled),
            () = sleep_until(idle) => return Err(McpError::Timeout),
            result = program.open(&self.stop) => result?,
        };
        self.phase.send_replace(Phase::Initializing(run.stdin));
        Ok((run.output, until))
    }

    async fn run(&self, mut output: ExecRun, root: &Root, until: Instant) -> Result<(), McpError> {
        let result = tokio::select! {
            biased;
            () = self.stop.cancelled() => Err(self.interruption()),
            result = self.serve(&mut output, root, until) => result,
        };
        // Retire pending requests before waiting for cleanup. Only an
        // interrupted reader still owes us the executor's terminal event.
        let terminal = match result {
            Ok(exit) => {
                self.fail(McpError::Transport);
                exit
            }
            Err(error) => {
                self.fail(error);
                output
                    .filter(|event| std::future::ready(matches!(event, ExecEvent::Exit(_))))
                    .next()
                    .await
            }
        };
        if terminal
            .as_ref()
            .is_some_and(ExecEvent::confirms_stdio_cleanup)
        {
            Ok(())
        } else {
            Err(McpError::Transport)
        }
    }

    async fn serve(
        &self,
        output: &mut ExecRun,
        root: &Root,
        until: Instant,
    ) -> Result<Option<ExecEvent>, McpError> {
        let read = self.read(output, root);
        tokio::pin!(read);
        // Before `initialized`, the last waiting caller owns cancellation.
        tokio::select! {
            biased;
            () = self.phase.closed() => return Err(McpError::Cancelled),
            result = self.initialize(until) => result?,
            result = &mut read => return result,
        }
        read.await
    }

    async fn initialize(&self, until: Instant) -> Result<(), McpError> {
        let mut capabilities = ClientCapabilities::default();
        capabilities.roots = Some(rmcp::model::RootsCapabilities::default());
        let params = InitializeRequestParams::new(
            capabilities,
            Implementation::new("ovo", env!("CARGO_PKG_VERSION")),
        )
        .with_protocol_version(ProtocolVersion::V_2025_11_25);
        let info: InitializeResult = self
            .request(
                InitializeRequest::new(params).into(),
                &self.stop,
                until,
                initialize_result,
            )
            .await?;
        if ![
            ProtocolVersion::V_2025_11_25,
            ProtocolVersion::V_2025_06_18,
            ProtocolVersion::V_2025_03_26,
            ProtocolVersion::V_2024_11_05,
        ]
        .contains(&info.protocol_version)
        {
            return Err(McpError::Protocol);
        }
        let writer = self.writer()?;
        let initialized =
            ClientJsonRpcMessage::notification(InitializedNotification::default().into());
        send(&writer, initialized)?;
        self.phase.send_replace(Phase::Ready(writer));
        Ok(())
    }

    async fn read(&self, output: &mut ExecRun, root: &Root) -> Result<Option<ExecEvent>, McpError> {
        // rmcp's compatibility decoder logs the raw line on parse errors.
        // Frame first, then decode the typed envelope without logging input.
        let mut codec = LinesCodec::new_with_max_length(LIMIT);
        let mut buffer = BytesMut::new();
        while let Some(event) = output.next().await {
            match event {
                ExecEvent::Output(chunk) => buffer.extend_from_slice(&chunk),
                ExecEvent::Stderr(_) => continue,
                terminal => return Ok(Some(terminal)),
            }
            while let Some(line) = codec.decode(&mut buffer).map_err(|_| McpError::Protocol)? {
                self.route(&line, root)?;
            }
        }
        Ok(None)
    }

    fn route(&self, line: &str, root: &Root) -> Result<(), McpError> {
        if line.is_empty() {
            return Ok(());
        }
        let message: Message = serde_json::from_str(line).map_err(|_| McpError::Protocol)?;
        match message {
            Message::Request(request) => {
                let reply = match request.request {
                    ServerRequest::ListRootsRequest(_) => ClientJsonRpcMessage::response(
                        ListRootsResult::new(vec![root.clone()]).into(),
                        request.id,
                    ),
                    ServerRequest::PingRequest(_) => {
                        ClientJsonRpcMessage::response(ClientResult::empty(()), request.id)
                    }
                    _ => ClientJsonRpcMessage::error(
                        ErrorData::new(ErrorCode::METHOD_NOT_FOUND, "unsupported method", None),
                        Some(request.id),
                    ),
                };
                send(&self.writer()?, reply)?;
            }
            Message::Notification(notification) => {
                if let ServerNotification::ProgressNotification(progress) =
                    notification.notification
                {
                    self.progress(&progress.params.progress_token.0);
                }
            }
            Message::Response(response) => self.reply(&response.id, Ok(response.result)),
            Message::Error(error) => {
                // rmcp fixes the error type to ErrorData, which also accepts
                // arrays. Only a wire object is a conclusive RPC rejection.
                let raw: Value = serde_json::from_str(line).map_err(|_| McpError::Protocol)?;
                if !raw.get("error").is_some_and(Value::is_object) {
                    return Err(McpError::Protocol);
                }
                self.reply(
                    &error.id.ok_or(McpError::Protocol)?,
                    Err(McpError::Protocol),
                );
            }
        }
        Ok(())
    }

    fn pending(&self) -> std::sync::MutexGuard<'_, HashMap<i64, Pending>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn progress(&self, token: &RequestId) {
        let Some(id) = local_id(token) else {
            return;
        };
        let pending = self.pending();
        let now = Instant::now();
        let Some(entry) = pending.get(&id) else {
            return;
        };
        if now >= *entry.expires.borrow() {
            return;
        }
        let next = now.checked_add(self.interval).unwrap_or(entry.until);
        entry.expires.send_replace(next.min(entry.until));
        drop(pending);
    }

    fn reply(&self, id: &RequestId, result: Result<JsonObject, McpError>) {
        let Some(number) = local_id(id) else {
            return;
        };
        let mut entries = self.pending();
        if let Some(pending) = entries.remove(&number)
            && Instant::now() < *pending.expires.borrow()
        {
            drop(pending.reply.send(result));
        }
    }

    pub(super) async fn request<T>(
        &self,
        mut request: ClientRequest,
        signal: &CancellationToken,
        until: Instant,
        decode: fn(JsonObject) -> Option<T>,
    ) -> Result<T, McpError> {
        let number = self.next.fetch_add(1, Ordering::Relaxed);
        let id = RequestId::Number(number);
        let tool = matches!(request, ClientRequest::CallToolRequest(_));
        request
            .get_meta_mut()
            .set_progress_token(ProgressToken(id.clone()));
        let frame = encode(ClientJsonRpcMessage::request(request, id))?;
        let writer = self.writer()?;
        let idle = deadline(self.interval)?.min(until);
        let permit = tokio::select! {
            biased;
            () = signal.cancelled() => return Err(McpError::Cancelled),
            () = self.stop.cancelled() => return Err(self.interruption()),
            () = sleep_until(idle) => {
                self.stop.cancel();
                return Err(McpError::Timeout);
            }
            permit = writer.reserve() => permit.map_err(|_| {
                self.stop.cancel();
                McpError::Transport
            })?,
        };
        let (reply, mut response) = oneshot::channel();
        let (expires, mut updates) = watch::channel(idle);
        {
            let mut entries = self.pending();
            if self.stop.is_cancelled() {
                return Err(self.interruption());
            }
            if signal.is_cancelled() {
                return Err(McpError::Cancelled);
            }
            if Instant::now() >= idle {
                self.stop.cancel();
                return Err(McpError::Timeout);
            }
            entries.insert(
                number,
                Pending {
                    reply,
                    expires,
                    until,
                },
            );
            permit.send(frame);
            drop(entries);
        }
        drop(writer);
        // A matching ID alone cannot confirm a tool's outcome. Only a valid
        // result or an explicit JSON-RPC error disarms the retirement guard.
        let retire = self.stop.clone().drop_guard();
        let error = loop {
            let wake = *updates.borrow_and_update();
            tokio::select! {
                biased;
                result = &mut response => match result {
                    Ok(Ok(value)) => {
                        if value.get("_meta").is_some_and(|meta| !meta.is_object()) {
                            break McpError::Protocol;
                        }
                        let Some(decoded) = decode(value) else { break McpError::Protocol };
                        retire.disarm();
                        return Ok(decoded);
                    }
                    Ok(Err(error)) => { retire.disarm(); return Err(error); }
                    Err(_) if Instant::now() >= wake => break McpError::Timeout,
                    Err(_) => break self.interruption(),
                },
                () = signal.cancelled() => break McpError::Cancelled,
                () = self.stop.cancelled() => break self.interruption(),
                Ok(()) = updates.changed() => {},
                () = sleep_until(wake) => break McpError::Timeout,
            }
        };
        if tool {
            return Err(McpError::OutcomeUnknown {
                request_id: number.unsigned_abs(),
            });
        }
        Err(error)
    }
}

fn encode(message: ClientJsonRpcMessage) -> Result<Bytes, McpError> {
    let mut buffer = BytesMut::new();
    JsonRpcMessageCodec::new_with_max_length(LIMIT)
        .encode(message, &mut buffer)
        .map_err(|_| McpError::Protocol)?;
    if buffer.len() > LIMIT + 1 {
        return Err(McpError::Protocol);
    }
    Ok(buffer.freeze())
}

fn send(writer: &Writer, message: ClientJsonRpcMessage) -> Result<(), McpError> {
    writer
        .try_send(encode(message)?)
        .map_err(|_| McpError::Transport)
}
