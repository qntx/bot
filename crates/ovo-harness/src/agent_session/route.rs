//! Ordered fan-out with backpressure only for unbounded producers.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures::Stream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use super::{MutableState, SessionEvent, Shared};

type Delivery = (SessionEvent, Option<OwnedSemaphorePermit>);

/// Complete, ordered session events. At 256 unread agent or shell events,
/// the producer waits until you read, drop this stream or cancel the operation.
/// Commands and settlement never wait for a reader.
#[derive(Debug)]
pub struct SessionEvents {
    receiver: mpsc::UnboundedReceiver<Delivery>,
    space: Arc<Semaphore>,
}

impl SessionEvents {
    /// Stop accepting new events while preserving the queued prefix for
    /// draining, for example when print mode receives a termination signal.
    pub fn close(&mut self) {
        self.receiver.close();
        self.space.close();
    }
}

impl Drop for SessionEvents {
    fn drop(&mut self) {
        self.close();
    }
}

impl Stream for SessionEvents {
    type Item = SessionEvent;

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.receiver.len(), None)
    }

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.receiver
            .poll_recv(cx)
            .map(|item| item.map(|(event, _)| event))
    }
}

pub(super) struct Route {
    sender: mpsc::UnboundedSender<Delivery>,
    space: Arc<Semaphore>,
}

impl Route {
    pub(super) fn channel() -> (Self, SessionEvents) {
        let (sender, receiver) = mpsc::unbounded_channel();
        let space = Arc::new(Semaphore::new(256));
        (
            Self {
                sender,
                space: Arc::clone(&space),
            },
            SessionEvents { receiver, space },
        )
    }

    fn reserve(&self) -> impl Future<Output = Option<OwnedSemaphorePermit>> + use<> {
        // A shell waiting on another route must not keep a finished run open.
        let space = Arc::clone(&self.space);
        async move { space.acquire_owned().await.ok() }
    }
}

impl Drop for Route {
    fn drop(&mut self) {
        // A run can finish while shell output waits on its still-live reader.
        self.space.close();
    }
}

impl MutableState {
    fn routes(&self) -> impl Iterator<Item = &Route> {
        self.active_sender
            .iter()
            .chain(&self.manual_compaction_sender)
            .chain(&self.navigation_sender)
            .chain(&self.subscribers)
    }

    fn prune(&mut self) {
        self.active_sender.take_if(|route| route.sender.is_closed());
        self.manual_compaction_sender
            .take_if(|route| route.sender.is_closed());
        self.navigation_sender
            .take_if(|route| route.sender.is_closed());
        self.subscribers.retain(|route| !route.sender.is_closed());
    }

    pub(super) fn push(
        &mut self,
        event: &SessionEvent,
        mut permits: impl Iterator<Item = OwnedSemaphorePermit>,
    ) {
        if let super::extensions::ExtensionRoute::Live(extensions) = &self.extensions {
            super::extensions::observe_session_event(&extensions.current(), event);
        }
        for route in self.routes() {
            // A reader can disappear between reservation and dispatch.
            drop(route.sender.send((event.clone(), permits.next())));
        }
        self.prune();
    }
}

impl Shared {
    pub(super) fn emit(&self, event: &SessionEvent) {
        self.lock().push(event, std::iter::empty());
    }

    pub(super) async fn emit_output(&self, event: SessionEvent, token: &CancellationToken) {
        'reserve: loop {
            let waits = {
                let mut state = self.lock();
                state.prune();
                state.routes().map(Route::reserve).collect::<Vec<_>>()
            };
            let mut permits = Vec::with_capacity(waits.len());
            for wait in waits {
                tokio::select! {
                    biased;
                    () = token.cancelled() => return self.emit(&event),
                    permit = wait => match permit {
                        Some(permit) => permits.push(permit),
                        None => continue 'reserve,
                    }
                }
            }
            // A route may have joined or finished during reservation.
            let mut state = self.lock();
            if state
                .routes()
                .map(|route| Arc::as_ptr(&route.space))
                .eq(permits.iter().map(|permit| Arc::as_ptr(permit.semaphore())))
            {
                state.push(&event, permits.into_iter());
                return;
            }
            drop(state);
        }
    }
}
