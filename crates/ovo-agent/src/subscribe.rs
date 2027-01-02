//! Bounded per-subscriber event queues.

#![expect(
    clippy::excessive_nesting,
    reason = "backward coalescing scans mirror the specified queue policy"
)]

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll, Waker};

use futures::Stream;

use crate::event::AgentEvent;

/// Error yielded once when a subscriber's bounded queue overflows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("subscriber fell behind by more than {capacity} events")]
pub struct Lagged {
    /// Queue capacity that was exceeded.
    pub capacity: usize,
}

#[derive(Debug)]
pub(crate) struct SubscriberState {
    pub(crate) capacity: usize,
    pub(crate) queue: VecDeque<Result<AgentEvent, Lagged>>,
    pub(crate) closed: bool,
    pub(crate) waker: Option<Waker>,
}

impl SubscriberState {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            queue: VecDeque::new(),
            closed: false,
            waker: None,
        }
    }
}

pub(crate) fn push_event(state: &Arc<Mutex<SubscriberState>>, event: &AgentEvent) {
    let waker = {
        let mut state = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed {
            return;
        }
        if state.queue.len() < state.capacity {
            state.queue.push_back(Ok(event.clone()));
        } else if !coalesce(&mut state, event) {
            state.queue.clear();
            let capacity = state.capacity;
            state.queue.push_back(Err(Lagged { capacity }));
            state.closed = true;
        }
        state.waker.take()
    };
    if let Some(waker) = waker {
        waker.wake();
    }
}

/// Detach every subscriber from the registry and close it: buffered items
/// still drain, later pushes are rejected, and a parked `poll_next` wakes to
/// end once the queue is empty. Wakers run outside every lock so a re-entrant
/// waker cannot deadlock against either mutex.
pub(crate) fn close_all(
    registry: &Mutex<std::collections::HashMap<u64, Arc<Mutex<SubscriberState>>>>,
) {
    let states = registry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .drain()
        .map(|(_, state)| state)
        .collect::<Vec<_>>();
    for state in states {
        let waker = {
            let mut state = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.closed = true;
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

fn coalesce(state: &mut SubscriberState, event: &AgentEvent) -> bool {
    match event {
        AgentEvent::MessageUpdate { .. } => {
            for index in (0..state.queue.len()).rev() {
                match state.queue.get(index) {
                    Some(Ok(AgentEvent::MessageUpdate { .. })) => {
                        if let Some(slot) = state.queue.get_mut(index) {
                            *slot = Ok(event.clone());
                        }
                        return true;
                    }
                    Some(Ok(AgentEvent::ToolExecutionUpdate { .. })) => {}
                    _ => break,
                }
            }
            false
        }
        AgentEvent::ToolExecutionUpdate { tool_call_id, .. } => {
            for index in (0..state.queue.len()).rev() {
                match state.queue.get(index) {
                    Some(Ok(AgentEvent::ToolExecutionUpdate {
                        tool_call_id: existing,
                        ..
                    })) if existing == tool_call_id => {
                        if let Some(slot) = state.queue.get_mut(index) {
                            *slot = Ok(event.clone());
                        }
                        return true;
                    }
                    Some(Ok(
                        AgentEvent::ToolExecutionUpdate { .. } | AgentEvent::MessageUpdate { .. },
                    )) => {}
                    _ => break,
                }
            }
            false
        }
        _ => false,
    }
}

/// A bounded event subscription. Dropping it unsubscribes.
///
/// The queue holds `capacity.max(1)` events. A full queue coalesces a new
/// `message_update` into the most recent queued `message_update` reachable by
/// scanning back over update events only, and likewise for
/// `tool_execution_update` with the same call id. Any other overflow clears
/// the queue, yields `Err(Lagged)` once, and ends the subscription.
/// Dropping the last `Agent` owner ends it the same way: items already
/// buffered still drain before the stream yields `None`.
#[derive(Debug)]
pub struct Subscription {
    pub(crate) id: u64,
    pub(crate) state: Arc<Mutex<SubscriberState>>,
    pub(crate) registry: Weak<Mutex<std::collections::HashMap<u64, Arc<Mutex<SubscriberState>>>>>,
}

impl Stream for Subscription {
    type Item = Result<AgentEvent, Lagged>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(item) = state.queue.pop_front() {
            return Poll::Ready(Some(item));
        }
        if state.closed {
            return Poll::Ready(None);
        }
        state.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade()
            && let Ok(mut registry) = registry.lock()
        {
            registry.remove(&self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assistant() -> Box<ovo_ai::types::message::AssistantMessage> {
        Box::new(
            serde_json::from_value(serde_json::json!({
                "role":"assistant","content":[],"api":"faux","provider":"faux","model":"faux-1",
                "usage":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,
                    "cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
                "stopReason":"pending","timestamp":0
            }))
            .expect("assistant"),
        )
    }

    fn message_update(text: &str) -> AgentEvent {
        AgentEvent::MessageUpdate {
            message: crate::AgentMessage::Assistant(assistant()),
            assistant_message_event: ovo_ai::stream::AssistantMessageEvent::TextDelta {
                content_index: 0,
                delta: text.to_owned(),
            },
        }
    }

    fn tool_update(id: &str, text: &str) -> AgentEvent {
        AgentEvent::ToolExecutionUpdate {
            tool_call_id: id.to_owned(),
            tool_name: "tool".to_owned(),
            args: serde_json::Value::Object(serde_json::Map::new()),
            partial_result: crate::AgentToolResult::text(text),
            parent_tool_call_id: None,
        }
    }

    #[test]
    fn message_updates_coalesce_backward_over_updates_only() {
        let state = Arc::new(Mutex::new(SubscriberState::new(2)));
        push_event(&state, &message_update("one"));
        push_event(&state, &tool_update("call", "partial"));
        push_event(&state, &message_update("two"));
        let queue = &state.lock().expect("state").queue;
        assert_eq!(queue.len(), 2);
        assert!(matches!(
            &queue[0],
            Ok(AgentEvent::MessageUpdate {
                assistant_message_event: ovo_ai::stream::AssistantMessageEvent::TextDelta { delta, .. },
                ..
            }) if delta == "two"
        ));
    }

    #[test]
    fn tool_updates_coalesce_only_for_the_same_call() {
        let state = Arc::new(Mutex::new(SubscriberState::new(2)));
        push_event(&state, &tool_update("call", "one"));
        push_event(&state, &message_update("message"));
        push_event(&state, &tool_update("call", "two"));
        let queue = &state.lock().expect("state").queue;
        assert_eq!(queue.len(), 2);
        assert!(matches!(
            &queue[0],
            Ok(AgentEvent::ToolExecutionUpdate { partial_result, .. })
                if matches!(&partial_result.content.first().expect("content"), ovo_ai::types::content::UserContentBlock::Text(text) if text.text == "two")
        ));

        let overflow_state = Arc::new(Mutex::new(SubscriberState::new(1)));
        push_event(&overflow_state, &tool_update("call", "one"));
        push_event(&overflow_state, &tool_update("other", "two"));
        let overflow_queue = &overflow_state.lock().expect("state").queue;
        assert_eq!(overflow_queue.len(), 1);
        assert!(matches!(
            overflow_queue.front(),
            Some(Err(Lagged { capacity: 1 }))
        ));
    }

    #[test]
    fn lifecycle_overflow_yields_one_lagged_error_then_ends() {
        let state = Arc::new(Mutex::new(SubscriberState::new(1)));
        push_event(&state, &AgentEvent::AgentStart);
        push_event(&state, &AgentEvent::TurnStart);
        push_event(
            &state,
            &AgentEvent::TurnEnd {
                message: crate::AgentMessage::Assistant(assistant()),
                tool_results: Vec::new(),
            },
        );
        let state_guard = state.lock().expect("state");
        assert_eq!(state_guard.queue.len(), 1);
        assert!(matches!(
            state_guard.queue.front(),
            Some(Err(Lagged { capacity: 1 }))
        ));
        assert!(state_guard.closed);
        drop(state_guard);
    }
}
