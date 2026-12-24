use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use ovo_agent::AgentTool;
use ovo_ai::provider::BoxFuture;
use ovo_session::SessionHeader;
use serde_json::Value;
use tokio::sync::watch;
use tokio::time::{self, Instant};

use crate::registrar::Registrations;
use crate::{
    Command, Contribution, Extension, ExtensionError, ExtensionKind, Flag, Registrar, Renderer,
};

/// A host notification, an input rewrite or a runner-local message.
#[derive(Debug)]
pub enum ExtensionEvent {
    /// Registration is complete and background work may begin.
    SessionStart(SessionHeader),
    /// Text to transform or veto.
    Input(String),
    /// Channel name and JSON payload.
    Bus(String, Value),
}

type Response<'a, T> = BoxFuture<'a, Result<T, ExtensionError>>;
type StartHandler = dyn for<'a> Fn(&'a SessionHeader, Bus<'a>) -> Response<'a, ()> + Send + Sync;
type BusHandler = dyn Fn(&Value) -> Response<'_, ()> + Send + Sync;

/// Callbacks are awaited sequentially. They must yield cooperatively.
pub enum Handler {
    /// Start session work with a scoped bus publisher.
    SessionStart(Box<StartHandler>),
    /// Return the next input text or an error, including [`ExtensionError::Veto`].
    Input(Box<dyn Fn(String) -> Response<'static, String> + Send + Sync>),
    /// Receive messages only on this channel.
    Bus(String, Box<BusHandler>),
}

impl fmt::Debug for Handler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SessionStart(_) => "SessionStart",
            Self::Input(_) => "Input",
            Self::Bus(..) => "Bus",
        })
    }
}

/// Explicit cancellation handle scoped to a single registration.
#[derive(Clone, Debug)]
pub struct Subscription(Arc<AtomicBool>);

impl Subscription {
    /// Remove this listener from future snapshots. Safe to call repeatedly.
    pub fn unsubscribe(&self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(super) struct Listener {
    owner: String,
    handler: Handler,
    active: Subscription,
}

impl Listener {
    pub(super) fn new(owner: String, handler: Handler) -> (Self, Subscription) {
        let active = Subscription(Arc::new(AtomicBool::new(true)));
        (
            Self {
                owner,
                handler,
                active: active.clone(),
            },
            active,
        )
    }
}

/// Publisher borrowed from a single runner. Cannot outlive the session.
#[derive(Clone, Copy, Debug)]
pub struct Bus<'a>(&'a Runner);

impl Bus<'_> {
    /// Await subscribed callbacks in order, isolating notification failures.
    pub async fn emit(self, channel: &str, payload: Value) {
        self.0.emit(channel, &payload).await;
    }
}

async fn timed<'a, T>(
    owner: &str,
    event: &'static str,
    call: impl FnOnce() -> Response<'a, T> + Send,
) -> Result<T, ExtensionError> {
    let deadline = Instant::now() + Duration::from_secs(30);
    // Give expiry priority even if the handler becomes ready on the same tick.
    // A non-yielding final poll can also cross the deadline.
    let result = tokio::select! {
        biased;
        () = time::sleep_until(deadline) => Err(ExtensionError::Timeout),
        result = async { call().await } => {
            if Instant::now() >= deadline { Err(ExtensionError::Timeout) } else { result }
        }
    };
    result.map_err(|error| error.at(owner, event))
}

/// One session's committed extension registrations.
pub struct Runner {
    registrations: Registrations,
    diagnostics: Vec<ExtensionError>,
    errors: watch::Sender<Option<ExtensionError>>,
}

impl fmt::Debug for Runner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runner")
            .field("diagnostics", &self.diagnostics)
            .finish_non_exhaustive()
    }
}

impl Runner {
    /// Await linked factories in host order, then built-ins in host order.
    pub async fn load(items: Vec<Arc<dyn Extension>>) -> Self {
        Self::load_with_disabled(items, &[]).await
    }

    /// Skip the named built-ins before invoking any of their factory code.
    pub async fn load_with_disabled(mut items: Vec<Arc<dyn Extension>>, disabled: &[&str]) -> Self {
        items.sort_by_key(|item| item.kind() != ExtensionKind::Linked);
        let mut diagnostics = Vec::new();
        let mut staged = Vec::new();
        for item in items {
            if item.kind() != ExtensionKind::Linked && disabled.contains(&item.id()) {
                continue;
            }
            let mut r = Registrar::new(item.id(), item.kind());
            match item.register(&mut r).await {
                Ok(()) => staged.push(r),
                Err(error) => diagnostics.push(error.at(&r.owner, "register")),
            }
        }
        Self {
            registrations: Registrations::resolve(staged, &mut diagnostics),
            diagnostics,
            errors: watch::Sender::new(None),
        }
    }

    /// Observe the latest notification failure. Slow observers skip older errors.
    #[must_use]
    pub fn notification_errors(&self) -> watch::Receiver<Option<ExtensionError>> {
        self.errors.subscribe()
    }

    fn snapshot(&self) -> Vec<&Listener> {
        self.registrations
            .listeners
            .iter()
            .filter(|listener| listener.active.0.load(Ordering::Acquire))
            .collect()
    }

    async fn emit(&self, channel: &str, payload: &Value) {
        for listener in self.snapshot() {
            if let Handler::Bus(name, on_message) = &listener.handler
                && name == channel
                && let Err(error) = timed(&listener.owner, "bus", || on_message(payload)).await
            {
                self.errors.send_replace(Some(error));
            }
        }
    }

    async fn session_start(&self, header: &SessionHeader) {
        for listener in self.snapshot() {
            if let Handler::SessionStart(start) = &listener.handler
                && let Err(error) = timed(&listener.owner, "session_start", || {
                    start(header, Bus(self))
                })
                .await
            {
                self.errors.send_replace(Some(error));
            }
        }
    }

    async fn rewrite(&self, mut text: String) -> Result<ExtensionEvent, ExtensionError> {
        for listener in self.snapshot() {
            if let Handler::Input(rewrite) = &listener.handler {
                text = timed(&listener.owner, "input", || rewrite(text)).await?;
            }
        }
        Ok(ExtensionEvent::Input(text))
    }

    /// Dispatch a snapshot in load and registration order with 30 seconds
    /// per handler. Notification errors go to [`Self::notification_errors`].
    ///
    /// # Errors
    /// Input vetoes, failures and timeouts reject the operation immediately.
    pub async fn dispatch(&self, event: ExtensionEvent) -> Result<ExtensionEvent, ExtensionError> {
        match event {
            ExtensionEvent::Input(text) => return self.rewrite(text).await,
            ExtensionEvent::SessionStart(ref header) => self.session_start(header).await,
            ExtensionEvent::Bus(ref channel, ref value) => self.emit(channel, value).await,
        }
        Ok(event)
    }

    /// Registration failures and conflict warnings.
    #[must_use]
    pub fn diagnostics(&self) -> &[ExtensionError] {
        &self.diagnostics
    }

    /// Winning tools in load order.
    #[must_use]
    pub fn tools(&self) -> &[Contribution<Arc<dyn AgentTool>>] {
        &self.registrations.tools
    }

    /// Commands keyed by resolved invocation name.
    #[must_use]
    pub fn commands(&self) -> &[Contribution<Command>] {
        &self.registrations.commands
    }

    /// Winning flags in load order.
    #[must_use]
    pub fn flags(&self) -> &[Contribution<Flag>] {
        &self.registrations.flags
    }

    /// Custom message renderers by type.
    #[must_use]
    pub fn message_renderers(&self) -> &[Contribution<Renderer>] {
        &self.registrations.messages
    }

    /// Custom entry renderers by type.
    #[must_use]
    pub fn entry_renderers(&self) -> &[Contribution<Renderer>] {
        &self.registrations.entries
    }
}
