// Ported from earendil-works/pi packages/ai/src/auth/oauth/callback-server.ts (MIT).
//! One-shot loopback HTTP/1.1 OAuth callback server using `httparse`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, oneshot};
use tokio::task::AbortHandle;
use tokio_util::sync::CancellationToken;

use crate::auth::types::{AuthInteraction, AuthPrompt, AuthPromptKind};
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::provider::BoxFuture;

/// Strict upper bound on incoming callback request header bytes (16 KiB).
pub const MAX_CALLBACK_HEADER_BYTES: usize = 16 * 1024;
const MAX_PARSED_HEADERS: usize = 64;
const CONNECTION_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Options for starting a loopback [`CallbackServer`].
pub struct CallbackServerOptions<T> {
    /// Human-readable provider name shown on callback HTML pages.
    pub provider_name: String,
    /// Bind host (for example `"127.0.0.1"`).
    pub host: String,
    /// Bind port (`0` for ephemeral).
    pub port: u16,
    /// Host rendered in `redirect_uri` (defaults to `host`).
    pub redirect_host: Option<String>,
    /// Required URL path (for example `"/auth/callback"`).
    pub path: String,
    /// Expected `state` query parameter, when the flow sends one.
    pub state: Option<String>,
    /// Whether the callback query string must contain a non-empty `client_id`.
    pub require_client_id: bool,
    /// Optional overall callback timeout.
    pub timeout: Option<Duration>,
    /// Cancellation token for the login flow.
    pub signal: CancellationToken,
    /// Completion callback executed once after validating the callback query.
    pub complete:
        Arc<dyn Fn(CallbackParams) -> BoxFuture<'static, Result<T, ModelsError>> + Send + Sync>,
}

impl<T> std::fmt::Debug for CallbackServerOptions<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackServerOptions")
            .field("provider_name", &self.provider_name)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// Validated query parameters extracted from an OAuth redirect callback.
#[derive(Clone)]
pub struct CallbackParams {
    /// Authorization code from `code`.
    pub code: String,
    /// Optional issued `client_id` (required by `Sign in with ChatGPT`).
    pub client_id: Option<String>,
}

impl std::fmt::Debug for CallbackParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackParams")
            .field("code", &"<redacted>")
            .field("has_client_id", &self.client_id.is_some())
            .finish()
    }
}

/// Outcome of racing a loopback callback server against a manual-code prompt.
#[derive(Debug)]
pub enum CallbackOrManual<T> {
    /// Browser redirect completed on the loopback server.
    Callback(T),
    /// User pasted a redirect URL or authorization code manually.
    Manual(String),
}

type CallbackComplete<T> =
    Arc<dyn Fn(CallbackParams) -> BoxFuture<'static, Result<T, ModelsError>> + Send + Sync>;

type CallbackSender<T> = oneshot::Sender<Result<Option<T>, ModelsError>>;
type CallbackReceiver<T> = oneshot::Receiver<Result<Option<T>, ModelsError>>;

const CALLBACK_UNCLAIMED: u8 = 0;
const CALLBACK_CLAIMED: u8 = 1;
const CALLBACK_CANCELLED: u8 = 2;

struct SharedState<T> {
    provider_name: String,
    path: String,
    expected_state: Option<String>,
    require_client_id: bool,
    claim_state: AtomicU8,
    settled: AtomicBool,
    sender: Mutex<Option<CallbackSender<T>>>,
    complete: CallbackComplete<T>,
    active_tasks: Mutex<Vec<AbortHandle>>,
}

impl<T: Send> SharedState<T> {
    async fn finish(&self, outcome: Result<Option<T>, ModelsError>) {
        if self.settled.swap(true, Ordering::SeqCst) {
            return;
        }
        let sender = self.sender.lock().await.take();
        if let Some(tx) = sender {
            drop(tx.send(outcome));
        }
    }

    async fn track_task(&self, handle: AbortHandle) {
        let mut tasks = self.active_tasks.lock().await;
        tasks.retain(|existing| !existing.is_finished());
        tasks.push(handle);
    }

    async fn abort_active_tasks(&self) {
        let tasks = {
            let mut guard = self.active_tasks.lock().await;
            std::mem::take(&mut *guard)
        };
        for handle in tasks {
            handle.abort();
        }
    }
}

/// Running loopback callback server that cleans up all sockets on [`Self::close`] or drop.
pub struct CallbackServer<T> {
    redirect_uri: String,
    receiver: Mutex<Option<CallbackReceiver<T>>>,
    shared: Arc<SharedState<T>>,
    shutdown: CancellationToken,
    accept_task: Mutex<Option<AbortHandle>>,
    timeout_task: Mutex<Option<AbortHandle>>,
}

impl<T> std::fmt::Debug for CallbackServer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackServer")
            .field("redirect_uri", &self.redirect_uri)
            .finish_non_exhaustive()
    }
}

impl<T> Drop for CallbackServer<T> {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Ok(mut guard) = self.accept_task.try_lock()
            && let Some(handle) = guard.take()
        {
            handle.abort();
        }
        if let Ok(mut guard) = self.timeout_task.try_lock()
            && let Some(handle) = guard.take()
        {
            handle.abort();
        }
        if let Ok(mut tasks) = self.shared.active_tasks.try_lock() {
            for handle in tasks.drain(..) {
                handle.abort();
            }
        }
    }
}

impl<T: Send + 'static> CallbackServer<T> {
    /// Bind and start the callback listener.
    ///
    /// # Errors
    /// Returns `std::io::Error` if binding fails (callers may inspect `ErrorKind::AddrInUse`).
    pub async fn start(options: CallbackServerOptions<T>) -> Result<Self, std::io::Error> {
        let bind_host = options.host.trim_matches(|c| c == '[' || c == ']');
        let listener = TcpListener::bind((bind_host, options.port)).await?;
        let address = listener.local_addr()?;
        let redirect_host = options
            .redirect_host
            .as_deref()
            .unwrap_or(&options.host)
            .trim_matches(|c| c == '[' || c == ']');
        let formatted_host = if redirect_host.contains(':') {
            format!("[{redirect_host}]")
        } else {
            redirect_host.to_owned()
        };
        let redirect_uri = format!("http://{formatted_host}:{}{}", address.port(), options.path);
        let (tx, rx) = oneshot::channel();
        let shared = Arc::new(SharedState {
            provider_name: options.provider_name,
            path: options.path,
            expected_state: options.state,
            require_client_id: options.require_client_id,
            claim_state: AtomicU8::new(CALLBACK_UNCLAIMED),
            settled: AtomicBool::new(false),
            sender: Mutex::new(Some(tx)),
            complete: options.complete,
            active_tasks: Mutex::new(Vec::new()),
        });
        let shutdown = CancellationToken::new();
        let accept_handle = spawn_accept_loop(listener, Arc::clone(&shared), shutdown.clone());
        let timeout_handle = spawn_watchdog(
            Arc::clone(&shared),
            options.signal,
            options.timeout,
            shutdown.clone(),
        );
        Ok(Self {
            redirect_uri,
            receiver: Mutex::new(Some(rx)),
            shared,
            shutdown,
            accept_task: Mutex::new(Some(accept_handle)),
            timeout_task: Mutex::new(Some(timeout_handle)),
        })
    }

    /// Computed `http://<redirect_host>:<bound_port><path>` URL.
    #[must_use]
    pub fn redirect_uri(&self) -> &str {
        &self.redirect_uri
    }

    /// Wait for the callback result, `None` if cancelled via [`Self::cancel`].
    ///
    /// # Errors
    /// Returns `ModelsErrorCode::Oauth` on callback failure, cancellation, or timeout.
    pub async fn wait(&self) -> Result<Option<T>, ModelsError> {
        let rx = self.receiver.lock().await.take();
        let Some(rx) = rx else {
            return Ok(None);
        };
        rx.await.unwrap_or_else(|_| {
            Err(ModelsError::new(
                ModelsErrorCode::Oauth,
                "OAuth callback server closed",
            ))
        })
    }

    /// Cancel waiting if no valid callback has claimed completion yet.
    pub async fn cancel(&self) {
        if self
            .shared
            .claim_state
            .compare_exchange(
                CALLBACK_UNCLAIMED,
                CALLBACK_CANCELLED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            self.shared.finish(Ok(None)).await;
        }
    }

    /// Stop accepting connections and abort all active connection tasks immediately.
    pub async fn close(&self) {
        self.shutdown.cancel();
        self.shared
            .finish(Err(ModelsError::new(
                ModelsErrorCode::Oauth,
                "OAuth callback server closed",
            )))
            .await;
        let accept = self.accept_task.lock().await.take();
        if let Some(handle) = accept {
            handle.abort();
        }
        let timeout = self.timeout_task.lock().await.take();
        if let Some(handle) = timeout {
            handle.abort();
        }
        self.shared.abort_active_tasks().await;
    }
}

fn spawn_accept_loop<T: Send + 'static>(
    listener: TcpListener,
    shared: Arc<SharedState<T>>,
    shutdown: CancellationToken,
) -> AbortHandle {
    tokio::spawn(async move {
        loop {
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                accepted = listener.accept() => {
                    let Ok((stream, _addr)) = accepted else {
                        continue;
                    };
                    let conn_shared = Arc::clone(&shared);
                    let conn_shutdown = shutdown.clone();
                    let task = tokio::spawn(async move {
                        handle_connection(stream, conn_shared, conn_shutdown).await;
                    });
                    shared.track_task(task.abort_handle()).await;
                }
            }
        }
    })
    .abort_handle()
}

fn spawn_watchdog<T: Send + 'static>(
    shared: Arc<SharedState<T>>,
    signal: CancellationToken,
    timeout: Option<Duration>,
    shutdown: CancellationToken,
) -> AbortHandle {
    tokio::spawn(async move {
        match timeout {
            Some(duration) => {
                tokio::select! {
                    biased;
                    () = shutdown.cancelled() => {}
                    () = signal.cancelled() => {
                        shared
                            .finish(Err(ModelsError::new(ModelsErrorCode::Oauth, "Login cancelled")))
                            .await;
                    }
                    () = tokio::time::sleep(duration) => {
                        let msg = format!("{} sign-in timed out", shared.provider_name);
                        shared
                            .finish(Err(ModelsError::new(ModelsErrorCode::Oauth, msg)))
                            .await;
                    }
                }
            }
            None => {
                tokio::select! {
                    biased;
                    () = shutdown.cancelled() => {}
                    () = signal.cancelled() => {
                        shared
                            .finish(Err(ModelsError::new(ModelsErrorCode::Oauth, "Login cancelled")))
                            .await;
                    }
                }
            }
        }
    })
    .abort_handle()
}

enum ReadRequest {
    Parsed { method: String, target: String },
    TooLarge,
    Invalid,
}

async fn read_http_request(stream: &mut TcpStream) -> ReadRequest {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0_u8; 2048];
    loop {
        let remaining = MAX_CALLBACK_HEADER_BYTES.saturating_sub(buf.len());
        let read_limit = chunk.len().min(remaining.saturating_add(1));
        let slice = if read_limit <= chunk.len() {
            chunk.get_mut(..read_limit).unwrap_or(&mut [])
        } else {
            &mut chunk
        };
        let read = tokio::time::timeout(CONNECTION_READ_TIMEOUT, stream.read(slice)).await;
        let Ok(Ok(n)) = read else {
            return ReadRequest::Invalid;
        };
        if n == 0 {
            return ReadRequest::Invalid;
        }
        let received = slice.get(..n).unwrap_or(&[]);
        if buf.len().saturating_add(received.len()) > MAX_CALLBACK_HEADER_BYTES {
            return ReadRequest::TooLarge;
        }
        buf.extend_from_slice(received);
        let mut headers = [httparse::EMPTY_HEADER; MAX_PARSED_HEADERS];
        let mut req = httparse::Request::new(&mut headers);
        match req.parse(&buf) {
            Ok(httparse::Status::Complete(_)) => {
                let (Some(method), Some(path)) = (req.method, req.path) else {
                    return ReadRequest::Invalid;
                };
                return ReadRequest::Parsed {
                    method: method.to_owned(),
                    target: path.to_owned(),
                };
            }
            Ok(httparse::Status::Partial) => {}
            Err(_) => return ReadRequest::Invalid,
        }
    }
}

enum CallbackCheck {
    Accepted(CallbackParams),
    Reject {
        status: u16,
        reason: &'static str,
        allow: Option<&'static str>,
        title: String,
        detail: Option<String>,
        fatal: Option<ModelsError>,
    },
}

fn validate_callback_request<T>(
    method: &str,
    target: &str,
    shared: &SharedState<T>,
) -> CallbackCheck {
    let reject = |status, reason, allow, title: &str| CallbackCheck::Reject {
        status,
        reason,
        allow,
        title: title.to_owned(),
        detail: None,
        fatal: None,
    };
    if method != "GET" {
        return reject(
            405,
            "Method Not Allowed",
            Some("GET"),
            "Method not allowed.",
        );
    }
    let Ok(url) = url::Url::parse(&format!("http://localhost{target}")) else {
        return reject(400, "Bad Request", None, "Invalid callback URL.");
    };
    if url.path() != shared.path {
        return reject(404, "Not Found", None, "Callback route not found.");
    }
    let query: HashMap<String, String> = url.query_pairs().into_owned().collect();
    if let Some(expected) = &shared.expected_state
        && query.get("state").map(String::as_str) != Some(expected.as_str())
    {
        return reject(400, "Bad Request", None, "State mismatch.");
    }
    if shared.claim_state.load(Ordering::SeqCst) != CALLBACK_UNCLAIMED
        || shared.settled.load(Ordering::SeqCst)
    {
        return reject(
            409,
            "Conflict",
            None,
            "This sign-in has already been handled.",
        );
    }
    if let Some(error) = query.get("error").filter(|e| !e.is_empty()) {
        let description = query.get("error_description").unwrap_or(error);
        let title = format!("{} authorization failed.", shared.provider_name);
        let msg = format!(
            "{} authorization failed: {description}",
            shared.provider_name
        );
        return CallbackCheck::Reject {
            status: 400,
            reason: "Bad Request",
            allow: None,
            title,
            detail: Some(description.to_owned()),
            fatal: Some(ModelsError::new(ModelsErrorCode::Oauth, msg)),
        };
    }
    let Some(code) = query.get("code").filter(|c| !c.is_empty()).cloned() else {
        return reject(400, "Bad Request", None, "Missing authorization code.");
    };
    let client_id = if shared.require_client_id {
        let Some(id) = query
            .get("client_id")
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
        else {
            return reject(
                400,
                "Bad Request",
                None,
                "OpenAI OAuth registration callback did not contain an issued client ID.",
            );
        };
        Some(id)
    } else {
        None
    };
    if shared
        .claim_state
        .compare_exchange(
            CALLBACK_UNCLAIMED,
            CALLBACK_CLAIMED,
            Ordering::SeqCst,
            Ordering::SeqCst,
        )
        .is_err()
    {
        return reject(
            409,
            "Conflict",
            None,
            "This sign-in has already been handled.",
        );
    }
    CallbackCheck::Accepted(CallbackParams { code, client_id })
}

async fn drain_oversized_request(stream: &mut TcpStream) {
    let mut sink = [0_u8; 4096];
    let mut drained = 0_usize;
    while drained < 64 * 1024 {
        match tokio::time::timeout(Duration::from_millis(50), stream.read(&mut sink)).await {
            Ok(Ok(0) | Err(_)) | Err(_) => break,
            Ok(Ok(n)) => drained = drained.saturating_add(n),
        }
    }
}

async fn handle_connection<T: Send + 'static>(
    mut stream: TcpStream,
    shared: Arc<SharedState<T>>,
    shutdown: CancellationToken,
) {
    let parsed = tokio::select! {
        biased;
        () = shutdown.cancelled() => return,
        req = read_http_request(&mut stream) => req,
    };
    let (method, target) = match parsed {
        ReadRequest::Parsed { method, target } => (method, target),
        ReadRequest::TooLarge => {
            send_html(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                None,
                &error_html("Request headers too large.", None),
            )
            .await;
            drain_oversized_request(&mut stream).await;
            return;
        }
        ReadRequest::Invalid => {
            send_html(
                &mut stream,
                400,
                "Bad Request",
                None,
                &error_html("Invalid callback request.", None),
            )
            .await;
            return;
        }
    };
    let params = match validate_callback_request(&method, &target, &shared) {
        CallbackCheck::Accepted(params) => params,
        CallbackCheck::Reject {
            status,
            reason,
            allow,
            title,
            detail,
            fatal,
        } => {
            send_html(
                &mut stream,
                status,
                reason,
                allow,
                &error_html(&title, detail.as_deref()),
            )
            .await;
            if let Some(error) = fatal {
                shared.finish(Err(error)).await;
            }
            return;
        }
    };
    let result = (shared.complete)(params).await;
    match result {
        Ok(value) => {
            let msg = format!(
                "Signed in to {}. You may now close this page.",
                shared.provider_name
            );
            send_html(&mut stream, 200, "OK", None, &success_html(&msg)).await;
            shared.finish(Ok(Some(value))).await;
        }
        Err(error) => {
            let title = format!("{} sign-in failed.", shared.provider_name);
            send_html(
                &mut stream,
                502,
                "Bad Gateway",
                None,
                &error_html(&title, Some(&error.to_string())),
            )
            .await;
            shared.finish(Err(error)).await;
        }
    }
}

async fn send_html(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    allow: Option<&str>,
    body: &str,
) {
    let allow_header = allow.map_or_else(String::new, |value| format!("Allow: {value}\r\n"));
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n{allow_header}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    drop(stream.write_all(response.as_bytes()).await);
    drop(stream.flush().await);
    drop(stream.shutdown().await);
}

fn escape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn success_html(message: &str) -> String {
    let safe = escape_html(message);
    format!("<!doctype html><html><body><h1>{safe}</h1></body></html>")
}

fn error_html(message: &str, detail: Option<&str>) -> String {
    let safe_message = escape_html(message);
    let detail_html =
        detail.map_or_else(String::new, |text| format!("<p>{}</p>", escape_html(text)));
    format!("<!doctype html><html><body><h1>{safe_message}</h1>{detail_html}</body></html>")
}

/// Race a loopback callback (when started) against a manual code/URL prompt.
///
/// # Errors
/// Returns `ModelsErrorCode::Oauth` if the winning side fails or cancels.
pub async fn wait_for_callback_or_manual_input<T: Send + 'static>(
    interaction: &Arc<dyn AuthInteraction>,
    callback: Option<&CallbackServer<T>>,
    message: &str,
    placeholder: &str,
) -> Result<CallbackOrManual<T>, ModelsError> {
    let manual_signal = interaction.signal().child_token();
    let prompt_interaction = Arc::clone(interaction);
    let prompt = AuthPrompt {
        kind: AuthPromptKind::ManualCode {
            message: message.to_owned(),
            placeholder: Some(placeholder.to_owned()),
        },
        signal: Some(manual_signal.clone()),
    };
    let manual_fut = prompt_interaction.prompt(prompt);
    let Some(callback) = callback else {
        let input = manual_fut.await?;
        manual_signal.cancel();
        return Ok(CallbackOrManual::Manual(input));
    };
    let cb_fut = callback.wait();
    tokio::pin!(manual_fut);
    tokio::pin!(cb_fut);
    tokio::select! {
        biased;
        cb_res = &mut cb_fut => {
            manual_signal.cancel();
            cb_res?.map_or_else(
                || Err(ModelsError::new(ModelsErrorCode::Oauth, "Login cancelled")),
                |value| Ok(CallbackOrManual::Callback(value)),
            )
        }
        manual_res = &mut manual_fut => {
            manual_signal.cancel();
            callback.cancel().await;
            if !interaction.signal().is_cancelled()
                && let Some(value) = cb_fut.await?
            {
                return Ok(CallbackOrManual::Callback(value));
            }
            let input = manual_res?;
            Ok(CallbackOrManual::Manual(input))
        }
    }
}

/// Return the loopback bind address host (`PI_OAUTH_CALLBACK_HOST` or `"127.0.0.1"`).
#[must_use]
pub fn callback_host_from_env(env: &dyn crate::auth::env::Env) -> String {
    crate::auth::env::env_get(env, "PI_OAUTH_CALLBACK_HOST")
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| String::from("127.0.0.1"))
}
