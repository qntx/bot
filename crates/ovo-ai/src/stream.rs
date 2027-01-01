// Ported from earendil-works/pi packages/ai/src/utils/event-stream.ts (MIT).
//! Events and folding of one assistant response.
//!
//! Port of `AssistantMessageEventStream` / `EventStream` and the way the
//! provider adapters mutate `output`: the sender emits wire events, the
//! consumer folds them into a live `AssistantMessage` (`partial()`), and
//! `result()` yields the message after the terminal `done`/`error`.
//!
//! `spawn` owns the producer task through a
//! `tokio_util::task::AbortOnDropHandle` — dropping the stream aborts
//! it. `channel` only wires a bounded `tokio::sync::mpsc` queue.

pub mod accumulator;
pub mod event;
#[cfg(feature = "http")]
pub(crate) mod publication;
#[cfg(feature = "http")]
pub(crate) mod recovery;
pub mod sender;
mod timing;

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

pub use accumulator::AssistantMessageAccumulator;
use accumulator::is_terminal;
pub use event::{AssistantMessageEvent, DoneReason, ErrorReason};
use sender::Item;
pub use sender::{AssistantStreamSender, Metadata, StreamClosed};
pub use timing::StreamTimingChain;
use tokio::sync::mpsc;

use crate::types::content::StopReason;
use crate::types::message::AssistantMessage;

/// `AssistantStream::spawn` without a running Tokio runtime.
#[derive(Debug, thiserror::Error)]
#[error("no Tokio runtime is running: stream producers must be spawned inside a runtime")]
pub struct SpawnError(#[source] pub tokio::runtime::TryCurrentError);

/// The consuming stream of one assistant response (`partial()` + `result()`).
pub struct AssistantStream {
    receiver: mpsc::Receiver<Item>,
    acc: AssistantMessageAccumulator,
    done: bool,
    producer: Option<tokio_util::task::AbortOnDropHandle<()>>,
}

impl AssistantStream {
    /// The channel producer and consumer; `base` is the adapter's
    /// `AssistantMessage` literal and `capacity` bounds the event queue.
    /// The consumer owns the accumulator from creation, so a producer that
    /// fails before `start` still yields `base` as the final message.
    #[must_use]
    pub fn channel(base: AssistantMessage, capacity: usize) -> (AssistantStreamSender, Self) {
        let (sender, receiver) = mpsc::channel(capacity.max(1));
        (
            AssistantStreamSender::new(sender),
            Self {
                receiver,
                acc: AssistantMessageAccumulator::new(base),
                done: false,
                producer: None,
            },
        )
    }

    /// `spawn`: channel + a producer task on the current runtime.
    /// Dropping the stream aborts the producer; the producer is not
    /// awaited (panics are outside the contract).
    ///
    /// # Errors
    /// [`SpawnError`] when no Tokio runtime is running on the current
    /// thread.
    pub fn spawn<Fut>(
        base: AssistantMessage,
        capacity: usize,
        producer: impl FnOnce(AssistantStreamSender) -> Fut + Send + 'static,
    ) -> Result<Self, SpawnError>
    where
        Fut: Future<Output = ()> + Send + 'static,
    {
        let handle = tokio::runtime::Handle::try_current().map_err(SpawnError)?;
        let (sender, mut stream) = Self::channel(base, capacity);
        let work = producer(sender);
        stream.producer = Some(tokio_util::task::AbortOnDropHandle::new(handle.spawn(work)));
        Ok(stream)
    }

    /// A producer-less stream that yields a single `error` event
    /// (`stopReason: error` with `error_message`) — the in-band error
    /// upstream encodes into the stream instead of throwing.
    #[must_use]
    pub fn failed(base: AssistantMessage, error_message: impl Into<String>) -> Self {
        let (sender, stream) = Self::channel(base, 16);
        sender.try_send_item(Item::Event(
            AssistantMessageEvent::Error {
                reason: ErrorReason::Error,
                error_message: error_message.into(),
            },
            None,
        ));
        drop(sender);
        stream
    }

    /// The message folded through the last yielded event.
    #[must_use]
    pub const fn partial(&self) -> &AssistantMessage {
        self.acc.message()
    }

    /// The final message: drains the remaining events. When the producer
    /// dropped without a terminal event (an adapter bug path), the message
    /// ends `stopReason: error` with an ovo-specific `errorMessage`.
    pub async fn result(mut self) -> AssistantMessage {
        while let Some(item) = self.receiver.recv().await {
            let _ = self.fold_item(item);
        }
        if !self.done {
            let message = self.acc.message_mut();
            if !is_terminal(message.stop_reason) {
                message.stop_reason = StopReason::Error;
                message.error_message = Some(String::from(
                    "producer dropped without a done or error event",
                ));
                self.acc.time();
            }
        }
        self.acc.into_message()
    }
}

impl AssistantStream {
    /// `lazyStream`'s forwarding: the inner stream's raw `Item`s pass
    /// through unchanged, so the outer accumulator folds exactly what
    /// the inner one would — `partial()` matches the direct stream after
    /// every event and each argument byte is parsed once.
    pub(crate) async fn forward(mut inner: Self, sender: &mut AssistantStreamSender) {
        while let Some(item) = inner.receiver.recv().await {
            if sender.send_item(item).await.is_err() {
                return;
            }
        }
    }
}

impl std::fmt::Debug for AssistantStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssistantStream").finish_non_exhaustive()
    }
}

impl AssistantStream {
    /// Fold one channel item into the accumulator; returns the wire event
    /// to yield when the item carries one (an `Item::Event` or the event
    /// synthesized from `ToolcallStart`, `ToolcallEnd` or a continued
    /// `ToolcallReplace`).
    fn fold_item(&mut self, item: Item) -> Option<AssistantMessageEvent> {
        match item {
            #[cfg(feature = "http")]
            Item::ClearResponseId => {
                self.acc.message_mut().response_id = None;
                None
            }
            #[cfg(feature = "http")]
            Item::Snapshot(reply) => {
                drop(reply.send(self.acc.message().clone()));
                None
            }
            Item::Meta(metadata) => {
                self.acc.apply_metadata(metadata);
                None
            }
            Item::Replace(message) => {
                self.acc.replace(*message);
                None
            }
            Item::Patch { index, block } => {
                self.acc.patch_block(index, block);
                None
            }
            Item::ToolcallStart { index, call } => {
                self.acc.toolcall_start(index, call);
                Some(AssistantMessageEvent::ToolcallStart {
                    content_index: index,
                })
            }
            Item::ToolcallReset { index, text } => {
                self.acc.toolcall_reset(index, &text);
                None
            }
            Item::ToolcallFields { index, call } => {
                self.acc.toolcall_fields(index, call);
                None
            }
            // `toolcall_finish` already sets the block's final fields —
            // re-applying the event here would reopen the fold it closed.
            Item::ToolcallEnd { index } => toolcall_end_event(&mut self.acc, index),
            Item::ToolcallReplace { index, text } => self
                .acc
                .toolcall_replace(index, &text)
                .map(|delta| toolcall_delta_event(index, delta)),
            Item::DeferredTerminal {
                mut message,
                timing,
                event,
            } => {
                message.duration_ms = *timing.get_or_init(|| message.duration_ms);
                self.acc.replace(*message);
                Some(event)
            }
            Item::Event(event, classification) => {
                self.acc.apply(&event);
                if classification.is_some() {
                    self.acc.message_mut().error_classification = classification;
                }
                Some(event)
            }
        }
    }
}

/// Synthesize the public `toolcall_end` event from the accumulator's
/// fold (`Item::ToolcallEnd`).
fn toolcall_end_event(
    acc: &mut AssistantMessageAccumulator,
    index: usize,
) -> Option<AssistantMessageEvent> {
    acc.toolcall_finish(index)
        .map(|call| AssistantMessageEvent::ToolcallEnd {
            content_index: index,
            tool_call: call,
        })
}

/// Synthesize the public `toolcall_delta` event for a continued
/// `Item::ToolcallReplace`; the accumulator already folded the changes.
/// `done`/`error` end the stream.
const fn terminal_event(event: &AssistantMessageEvent) -> bool {
    matches!(
        event,
        AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
    )
}

/// Synthesize the public `toolcall_delta` event for a continued
/// `Item::ToolcallReplace`; the accumulator already folded the changes.
const fn toolcall_delta_event(index: usize, delta: String) -> AssistantMessageEvent {
    AssistantMessageEvent::ToolcallDelta {
        content_index: index,
        delta,
    }
}

impl futures::Stream for AssistantStream {
    type Item = AssistantMessageEvent;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        loop {
            let item = match self.receiver.poll_recv(context) {
                Poll::Ready(Some(item)) => item,
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            };
            if let Some(event) = self.fold_item(item) {
                self.done = self.done || terminal_event(&event);
                return Poll::Ready(Some(event));
            }
        }
    }
}
#[cfg(test)]
#[expect(
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test code asserts freely"
)]
mod tests {
    use futures::StreamExt;
    use serde_json::json;

    use crate::stream::accumulator::wall_ms;
    use crate::stream::*;
    use crate::types::api::Api;
    use crate::types::content::{AssistantContentBlock, StopReason, TextContent, ToolCall};
    use crate::types::message::AssistantMessage;
    use crate::types::usage::{Usage, UsageCost};

    fn base() -> AssistantMessage {
        AssistantMessage {
            content: Vec::new(),
            api: Api::ANTHROPIC_MESSAGES,
            provider: crate::types::api::ProviderId::ANTHROPIC,
            model: String::from("m"),
            usage: Usage {
                input: 0,
                output: 0,
                cache_read: 0,
                cache_write: 0,
                total_tokens: 0,
                cost: UsageCost {
                    input: 0.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                    total: 0.0,
                    total_from_provider: None,
                },
                cache_write1h: None,
                reasoning: None,
                image_output: None,
            },
            stop_reason: StopReason::Pending,
            timestamp: wall_ms(),
            provider_thinking_level: None,
            response_id: None,
            response_model: None,
            raw_stop_reason: None,
            error_classification: None,
            error_message: None,
            diagnostics: None,
            deferred: None,
            end_turn: None,
            duration_ms: None,
            thinking_level: None,
        }
    }

    /// Upstream "emits text events and resolves with the final message".
    #[test]
    fn text_flow() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.start().await.map_err(|e| e.to_string()).unwrap();
            let index = tx.text_start().await.unwrap_or(0);
            assert!(tx.text_delta(index, "he").await.is_ok());
            assert!(tx.text_delta(index, "llo").await.is_ok());
            assert!(
                tx.text_end(
                    index,
                    TextContent {
                        text: String::from("hello"),
                        text_signature: None
                    }
                )
                .await
                .is_ok()
            );
            assert!(tx.done(DoneReason::Stop).await.is_ok());
            let mut count = 0;
            while stream.next().await.is_some() {
                count += 1;
            }
            assert_eq!(count, 6);
            let message = stream.result().await;
            assert_eq!(message.content.len(), 1);
            let AssistantContentBlock::Text(block) = &message.content[0] else {
                panic!("expected text block");
            };
            assert_eq!(block.text, "hello");
            assert_eq!(message.stop_reason, StopReason::Stop);
            assert!(message.duration_ms.is_some());
        });
    }

    /// At the yielded `toolcall_start`, `partial()` already carries the
    /// call's id, name and initial arguments.
    #[test]
    fn toolcall_start_partial_carries_call() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            let call = ToolCall {
                id: String::from("call-1"),
                name: String::from("write"),
                arguments: serde_json::Map::from_iter([(String::from("path"), json!("a"))]),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            tx.start().await.ok();
            let index = tx.toolcall_start(call).await.unwrap_or(0);
            assert_eq!(stream.next().await, Some(AssistantMessageEvent::Start));
            assert_eq!(
                stream.next().await,
                Some(AssistantMessageEvent::ToolcallStart {
                    content_index: index
                })
            );
            let AssistantContentBlock::ToolCall(block) = &stream.partial().content[0] else {
                panic!("expected tool call");
            };
            assert_eq!(block.id, "call-1");
            assert_eq!(block.name, "write");
            assert_eq!(block.arguments["path"], json!("a"));
        });
    }

    /// Upstream "tool call deltas update partial arguments".
    #[test]
    fn toolcall_flow() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            let call = ToolCall {
                id: String::from("call-1"),
                name: String::from("write"),
                arguments: serde_json::Map::new(),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            tx.start().await.ok();
            let index = tx.toolcall_start(call).await.unwrap_or(0);
            tx.toolcall_delta(index, "{\"path\":\"a").await.ok();
            tx.toolcall_replace(index, "{\"path\":\"ab\",\"x\":1}")
                .await
                .ok();
            tx.toolcall_end(index).await.ok();
            tx.done(DoneReason::ToolUse).await.ok();
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            let AssistantContentBlock::ToolCall(block) = &message.content[0] else {
                panic!("expected tool call");
            };
            assert_eq!(block.id, "call-1");
            assert_eq!(block.arguments["path"], json!("ab"));
            assert_eq!(block.arguments["x"], json!(1));
            assert!(block.arguments_error.is_none());
        });
    }

    /// Initial arguments are the authoritative arguments when no argument
    /// text follows the start (deferred replay and providers with complete
    /// `input` at `content_block_start`).
    #[test]
    fn toolcall_initial_arguments_survive_without_deltas() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            let call = ToolCall {
                id: String::from("call-1"),
                name: String::from("write"),
                arguments: serde_json::Map::from_iter([(String::from("path"), json!("a"))]),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            tx.start().await.ok();
            let index = tx.toolcall_start(call).await.unwrap_or(0);
            tx.toolcall_end(index).await.ok();
            tx.done(DoneReason::ToolUse).await.ok();
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            let AssistantContentBlock::ToolCall(block) = &message.content[0] else {
                panic!("expected tool call");
            };
            assert_eq!(block.arguments["path"], json!("a"));
            assert!(block.arguments_error.is_none());
        });
    }

    /// A patched tool call's arguments are likewise authoritative when the
    /// patch is the final argument state and no argument text follows.
    #[test]
    fn toolcall_patched_arguments_survive_without_deltas() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            let call = ToolCall {
                id: String::from("call-1"),
                name: String::from("write"),
                arguments: serde_json::Map::new(),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            tx.start().await.ok();
            let index = tx.toolcall_start(call.clone()).await.unwrap_or(0);
            let patched = ToolCall {
                arguments: serde_json::Map::from_iter([(String::from("path"), json!("b"))]),
                ..call
            };
            tx.patch(index, AssistantContentBlock::ToolCall(patched))
                .await
                .ok();
            tx.toolcall_end(index).await.ok();
            tx.done(DoneReason::ToolUse).await.ok();
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            let AssistantContentBlock::ToolCall(block) = &message.content[0] else {
                panic!("expected tool call");
            };
            assert_eq!(block.arguments["path"], json!("b"));
            assert!(block.arguments_error.is_none());
        });
    }

    /// `toolcall_end` closes the fold: the channel item leaves no open
    /// fold state behind, and a wire fold ignores a delta arriving after
    /// the end instead of reparsing it into the finished arguments.
    #[test]
    fn toolcall_end_closes_fold_state() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.start().await.ok();
            let call = ToolCall {
                id: String::from("c1"),
                name: String::from("read"),
                arguments: serde_json::Map::new(),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            let index = tx.toolcall_start(call).await.unwrap_or(0);
            tx.toolcall_delta(index, r#"{"a":1}"#).await.ok();
            tx.toolcall_end(index).await.ok();
            tx.done(DoneReason::ToolUse).await.ok();
            while stream.next().await.is_some() {}
            assert_eq!(
                stream.acc.open_tool_calls(),
                0,
                "the end left fold state behind"
            );
        });

        let mut acc = AssistantMessageAccumulator::new(base());
        acc.apply(&AssistantMessageEvent::Start);
        acc.apply(&AssistantMessageEvent::ToolcallStart { content_index: 0 });
        acc.apply(&AssistantMessageEvent::ToolcallDelta {
            content_index: 0,
            delta: String::from(r#"{"a":1}"#),
        });
        acc.apply(&AssistantMessageEvent::ToolcallEnd {
            content_index: 0,
            tool_call: ToolCall {
                id: String::from("c1"),
                name: String::from("read"),
                arguments: serde_json::Map::from_iter([(String::from("a"), json!(1))]),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            },
        });
        acc.apply(&AssistantMessageEvent::ToolcallDelta {
            content_index: 0,
            delta: String::from(r#"{"b":2}"#),
        });
        let Some(AssistantContentBlock::ToolCall(block)) = acc.message().content.first() else {
            panic!("no tool call: {:?}", acc.message().content);
        };
        assert_eq!(
            serde_json::Value::Object(block.arguments.clone()),
            json!({"a": 1}),
            "a delta after toolcall_end must not reach the finished call"
        );
    }

    /// Upstream "error before start yields the base message as error".
    #[test]
    fn error_before_start() {
        futures::executor::block_on(async {
            let (tx, stream) = AssistantStream::channel(base(), 4);
            drop(tx);
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(message.error_message.is_some());
        });
    }

    /// Upstream "error event ends the stream with the error message".
    #[test]
    fn error_terminal() {
        futures::executor::block_on(async {
            let (mut tx, stream) = AssistantStream::channel(base(), 4);
            tx.start().await.ok();
            tx.error(ErrorReason::Error, String::from("boom"))
                .await
                .ok();
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert_eq!(message.error_message.as_deref(), Some("boom"));
        });
    }

    /// Upstream: a message predating the stream stays untimed.
    #[test]
    fn predated_timestamp_stays_untimed() {
        futures::executor::block_on(async {
            let mut aged = base();
            aged.timestamp = wall_ms() - 60_000;
            let (mut tx, stream) = AssistantStream::channel(aged, 4);
            tx.start().await.ok();
            tx.done(DoneReason::Stop).await.ok();
            let message = stream.result().await;
            assert!(message.duration_ms.is_none());
        });
    }
}

#[cfg(test)]
#[expect(
    clippy::panic,
    clippy::excessive_nesting,
    reason = "test code asserts freely"
)]
mod prop_tests {
    use futures::StreamExt;
    use proptest::prelude::*;
    use proptest::proptest;
    use serde_json::json;

    use crate::stream::*;
    use crate::types::content::{TextContent, ThinkingContent, ToolCall};
    use crate::types::message::AssistantMessage;

    fn base() -> AssistantMessage {
        serde_json::from_value(json!({
            "role": "assistant",
            "content": [],
            "api": "anthropic-messages",
            "provider": "anthropic",
            "model": "m",
            "usage": {
                "input": 0,
                "output": 0,
                "cacheRead": 0,
                "cacheWrite": 0,
                "totalTokens": 0,
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 },
            },
            "stopReason": "pending",
            "timestamp": 0,
        }))
        .unwrap_or_else(|e| panic!("base: {e}"))
    }

    #[cfg(feature = "http")]
    fn failure(key: &str, number: u32) -> AssistantMessage {
        let mut message = base();
        let quoted = json!([key]).to_string();
        message.response_id = Some(key.into());
        message.response_model = Some(format!("model-{key}"));
        message.provider_thinking_level = Some(key.into());
        message.raw_stop_reason = Some(quoted.clone());
        message.error_message = Some(format!("error: {quoted}"));
        message.stop_reason = StopReason::Error;
        message.diagnostics = Some(serde_json::from_value(json!([
            {"type":key,"timestamp":0,"error":{"message":quoted,"name":key,"stack":key,"code":key},"details":{"safe":true}},
            {"type":"code","timestamp":0,"error":{"message":"clean","code":number},"details":{"safe":true}},
            {"type":"key","timestamp":0,"details":{"items":[{(key):true}]}},
            {"type":"value","timestamp":0,"details":{"items":[quoted]}},
            {"type":"number","timestamp":0,"details":{"items":[number]}},
            {"type":"clean","timestamp":0,"details":{"value":"retained"}}
        ])).unwrap_or_else(|e|panic!("diagnostic fixture: {e}")));
        message
    }

    #[cfg(feature = "http")]
    #[tokio::test]
    async fn provider_publication_is_replaced_for_both_terminal_paths() {
        use crate::http::client::HttpClient;
        let http = HttpClient::default();
        let url = "http://127.0.0.1";
        let key = format!("MiXeD{}é", uuid::Uuid::new_v4().simple());
        let projected = key.bytes().map(char::from).collect::<String>();
        let keyed = http
            .prepare_post(url, &[("X-Api-Key", &key)])
            .expect("keyed");
        let empty = http.prepare_post(url, &[]).expect("empty");
        for deferred in [false, true] {
            let (mut first, mut protected) = AssistantStream::channel(base(), 2);
            let (mut second, cleared) = AssistantStream::channel(base(), 2);
            first.bind_provider(&keyed);
            second.bind_provider(&keyed);
            second.bind_provider(&empty);
            let message = failure(&projected, 42);
            for sender in [first, second] {
                sender
                    .finish_message(message.clone(), deferred.then(Default::default))
                    .await
                    .expect("terminal");
            }
            let event = protected.next().await.expect("event");
            assert!(!format!("{event:?} {:?}", protected.partial()).contains(&projected));
            let masked = protected.result().await;
            assert!(!json!(masked).to_string().contains(&projected));
            assert_eq!(masked.response_id.as_deref(), Some("<redacted>"));
            assert_eq!(
                cleared.result().await.response_id.as_ref(),
                Some(&projected)
            );
        }
    }

    #[cfg(feature = "http")]
    async fn published(
        mut message: AssistantMessage,
        headers: Option<&crate::http::headers::ProviderHeaders>,
        mode: u8,
    ) -> String {
        let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
        if let Some(headers) = headers {
            tx.set_request_headers(headers);
        }
        if mode == 0 {
            for item in [
                message.response_id.map(Metadata::ResponseId),
                message.response_model.map(Metadata::ResponseModel),
                message
                    .provider_thinking_level
                    .map(Metadata::ProviderThinkingLevel),
                message.raw_stop_reason.map(Metadata::RawStopReason),
            ]
            .into_iter()
            .flatten()
            .chain(
                message
                    .diagnostics
                    .take()
                    .into_iter()
                    .flatten()
                    .map(Metadata::Diagnostic),
            ) {
                assert!(tx.metadata(item).await.is_ok(), "enqueue metadata");
            }
            assert!(
                tx.error(
                    ErrorReason::Error,
                    message.error_message.unwrap_or_default()
                )
                .await
                .is_ok(),
                "enqueue error"
            );
        } else {
            let timing = (mode == 2).then(Default::default);
            assert!(
                tx.finish_message(message, timing).await.is_ok(),
                "enqueue terminal"
            );
        }
        let event = stream
            .next()
            .await
            .unwrap_or_else(|| panic!("missing terminal event"));
        let mut partial = stream.partial().clone();
        let mut result = stream.result().await;
        partial.duration_ms = None;
        result.duration_ms = None;
        assert_eq!(partial, result, "partial and final message");
        format!("{} {event:?} {partial:?}", json!([event, partial, result]))
    }

    #[cfg(feature = "http")]
    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, rng_seed: proptest::test_runner::RngSeed::Fixed(355), ..ProptestConfig::default() })]
        #[test]
        fn credentials_at_stream_exit(key in r"[!#-\[\]-~]{8,64}", number in 10_000_000u32..100_000_000) {
            futures::executor::block_on(async {
                let digits = number.to_string();
                let unrelated = serde_json::Map::from_iter([("api-key".into(), "unrelatedKey".into())]);
                let encoded: String = url::form_urlencoded::byte_serialize(key.as_bytes()).collect();
                for mode in 0..3 {
                    for (text, token) in [(&digits, &digits), (&key, &key), (&encoded, &key)] {
                        let mut headers = serde_json::Map::from_iter([
                            ("authorization".into(), format!("Bearer {token}").into()),
                        ]);
                        if token != &digits {
                            headers.insert("x-api-key".into(), digits.clone().into());
                        }
                        let original = failure(text, number);
                        let control = published(original.clone(), None, mode).await;
                        assert_eq!(published(original.clone(), Some(&unrelated), mode).await, control, "unrelated header");
                        let safe = published(original, Some(&headers), mode).await;
                        assert!(!safe.contains(text) && !safe.contains(&digits), "stream exit: {safe}");
                        assert!(safe.contains("<redacted>") && safe.contains("retained") && safe.contains("\"safe\":true"),
                            "independent diagnostic details: {safe}");
                    }
                }
            });
        }
    }

    #[derive(Clone, Debug)]
    enum Op {
        Text { deltas: Vec<String> },
        Thinking { deltas: Vec<String> },
        ToolCall { deltas: Vec<String> },
    }

    #[expect(clippy::cognitive_complexity, reason = "op dispatch is a flat match")]
    async fn drive(ops: &[Op]) -> (Vec<AssistantMessageEvent>, AssistantMessage) {
        let (mut tx, mut stream) = AssistantStream::channel(base(), 64);
        tx.start().await.ok();
        for op in ops {
            match op {
                Op::Text { deltas } => {
                    let i = tx.text_start().await.unwrap_or(0);
                    for delta in deltas {
                        tx.text_delta(i, delta).await.ok();
                    }
                    tx.text_end(
                        i,
                        TextContent {
                            text: deltas.concat(),
                            text_signature: None,
                        },
                    )
                    .await
                    .ok();
                }
                Op::Thinking { deltas } => {
                    let i = tx.thinking_start().await.unwrap_or(0);
                    for delta in deltas {
                        tx.thinking_delta(i, delta).await.ok();
                    }
                    tx.thinking_end(
                        i,
                        ThinkingContent {
                            thinking: deltas.concat(),
                            thinking_signature: None,
                            redacted: None,
                        },
                    )
                    .await
                    .ok();
                }
                Op::ToolCall { deltas } => {
                    let call: ToolCall = serde_json::from_value(json!({
                        "id": "c",
                        "name": "t",
                        "arguments": {},
                    }))
                    .unwrap_or_else(|e| panic!("call: {e}"));
                    let i = tx.toolcall_start(call).await.unwrap_or(0);
                    for delta in deltas {
                        tx.toolcall_delta(i, delta).await.ok();
                    }
                    tx.toolcall_end(i).await.ok();
                }
            }
        }
        tx.done(DoneReason::Stop).await.ok();
        let mut events = Vec::new();
        // Property (c): `partial()` after each yielded event equals a fresh
        // external fold of the events so far. Content-wise equality only:
        // metadata (usage/response id/…) may lead the public events since it
        // travels as internal items like upstream's live `output` mutations.
        let mut fold = AssistantMessageAccumulator::new(base());
        while let Some(event) = stream.next().await {
            fold.apply(&event);
            let actual = serde_json::to_value(stream.partial()).unwrap_or_default();
            let expected = serde_json::to_value(fold.message()).unwrap_or_default();
            for key in ["stopReason", "errorMessage"] {
                assert_eq!(
                    actual.get(key),
                    expected.get(key),
                    "partial() diverged at {key}"
                );
            }
            // Content: block fields set through internal patches (id/name,
            // signatures, initial args) lead the event-fold, like upstream's
            // live `output`; compare only the event-derived parts.
            let event_derived = |v: &serde_json::Value| -> serde_json::Value {
                serde_json::Value::Array(v["content"].as_array().map_or_default(|blocks| {
                    blocks
                        .iter()
                        .map(|block| {
                            let mut masked = serde_json::Map::new();
                            masked.insert("type".into(), block["type"].clone());
                            for key in ["text", "thinking", "arguments"] {
                                if let Some(value) = block.get(key) {
                                    masked.insert(key.into(), value.clone());
                                }
                            }
                            serde_json::Value::Object(masked)
                        })
                        .collect()
                }))
            };
            assert_eq!(
                event_derived(&actual),
                event_derived(&expected),
                "partial() content diverged"
            );
            events.push(event);
        }
        (events, stream.result().await)
    }

    fn delta_strategy() -> impl Strategy<Value = String> {
        prop::collection::vec(any::<char>(), 1..6)
            .prop_map(|chars| chars.into_iter().collect::<String>())
    }

    fn op_strategy() -> impl Strategy<Value = Op> {
        prop_oneof![
            prop::collection::vec(delta_strategy(), 0..4).prop_map(|deltas| Op::Text { deltas }),
            prop::collection::vec(delta_strategy(), 0..4)
                .prop_map(|deltas| Op::Thinking { deltas }),
            prop::collection::vec(delta_strategy(), 0..4)
                .prop_map(|deltas| Op::ToolCall { deltas }),
        ]
    }

    proptest! {
        /// Folding the yielded events with a fresh accumulator equals
        /// `result()` content-wise.
        #[test]
        fn fold_consistency(ops in prop::collection::vec(op_strategy(), 0..4)) {
            let (events, message) = futures::executor::block_on(drive(&ops));
            let mut acc = AssistantMessageAccumulator::new(base());
            for event in &events {
                acc.apply(event);
            }
            assert_eq!(
                serde_json::to_value(acc.message()).unwrap_or_default(),
                serde_json::to_value(&message).unwrap_or_default(),
            );
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::panic,
    clippy::excessive_nesting,
    reason = "test code asserts freely"
)]
mod sender_tests {
    use futures::StreamExt;
    use serde_json::json;

    use crate::stream::*;
    use crate::types::content::{
        AssistantContentBlock, StopReason, TextContent, ThinkingContent, ToolCall,
    };
    use crate::types::message::AssistantMessage;

    fn base() -> AssistantMessage {
        serde_json::from_value(json!({
            "role": "assistant",
            "content": [],
            "api": "anthropic-messages",
            "provider": "anthropic",
            "model": "m",
            "usage": {
                "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0,
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 },
            },
            "stopReason": "pending",
            "timestamp": 0,
        }))
        .unwrap_or_else(|e| panic!("base: {e}"))
    }

    /// Release-path: an ordering violation terminates the stream with
    /// `stopReason: error` and a violation `errorMessage`, never a panic.
    #[test]
    fn delta_for_unopened_index_terminates_with_error() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 8);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            tx.text_delta(7, "x").await.ok();
            let mut saw_error = false;
            while let Some(event) = stream.next().await {
                if let AssistantMessageEvent::Error {
                    reason,
                    error_message,
                } = &event
                {
                    saw_error = true;
                    assert_eq!(*reason, ErrorReason::Error);
                    assert!(error_message.contains("stream protocol violation"));
                }
            }
            assert!(saw_error);
            drop(tx);
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(
                message
                    .error_message
                    .unwrap_or_default()
                    .contains("text_delta")
            );
        });
    }

    /// Events after the terminal are protocol violations too.
    #[test]
    fn start_twice_terminates_with_error() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 8);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            tx.start().await.ok(); // second start: violation
            let mut saw_error = false;
            while let Some(event) = stream.next().await {
                if matches!(event, AssistantMessageEvent::Error { .. }) {
                    saw_error = true;
                }
            }
            assert!(saw_error);
            drop(tx);
            assert_eq!(stream.result().await.stop_reason, StopReason::Error);
        });
    }

    /// After the terminal event every sender method errs without
    /// emitting — a late delta never reaches the stream.
    #[test]
    fn delta_after_terminal_is_not_emitted() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 8);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            let index = tx.text_start().await.expect("text_start");
            tx.text_delta(index, "a").await.ok();
            // A protocol violation emits the terminal `error`; every later
            // call errs without sending.
            tx.text_delta(7, "x").await.ok();
            assert!(tx.text_delta(index, "late").await.is_err());
            let mut deltas = String::new();
            while let Some(event) = stream.next().await {
                if let AssistantMessageEvent::TextDelta { delta, .. } = event {
                    deltas.push_str(&delta);
                }
            }
            assert_eq!(deltas, "a");
        });
    }

    /// The first violation's message stays the final `errorMessage` — a
    /// `done()` after the violation errs instead of overwriting it.
    #[test]
    fn done_after_violation_keeps_the_first_message() {
        futures::executor::block_on(async {
            let (mut tx, stream) = AssistantStream::channel(base(), 8);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            tx.text_delta(7, "x").await.ok();
            assert!(tx.done(DoneReason::Stop).await.is_err());
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(
                message
                    .error_message
                    .unwrap_or_default()
                    .contains("text_delta")
            );
        });
    }

    /// `start` must precede every block; `block_start` before it is a
    /// protocol violation.
    #[test]
    fn block_before_start_is_a_violation() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 8);
            tx.skip_violation_asserts();
            tx.text_start().await.ok();
            let mut saw_error = false;
            while let Some(event) = stream.next().await {
                if let AssistantMessageEvent::Error { error_message, .. } = &event {
                    saw_error = true;
                    assert!(error_message.contains("before start"));
                }
            }
            assert!(saw_error);
        });
    }

    /// A violation recorded by an item-based method flushes immediately —
    /// `toolcall_end` on an index never opened sends the terminal `error`
    /// instead of the item, and `done()` errs.
    #[test]
    fn toolcall_end_violation_flushes_immediately() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 8);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            tx.toolcall_end(5).await.ok();
            assert!(tx.done(DoneReason::Stop).await.is_err());
            let mut toolcall_end = false;
            while let Some(event) = stream.next().await {
                toolcall_end =
                    toolcall_end || matches!(event, AssistantMessageEvent::ToolcallEnd { .. });
            }
            assert!(!toolcall_end, "the dropped item reached the stream");
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(
                message
                    .error_message
                    .unwrap_or_default()
                    .contains("toolcall_end")
            );
        });
    }

    /// `patch` sets an open block's fields without an event; they survive an
    /// `error` terminal.
    #[test]
    fn patch_sets_open_block_fields() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.start().await.ok();
            let index = tx.thinking_start().await.unwrap_or_default();
            tx.thinking_delta(index, "hm").await.ok();
            let block = ThinkingContent {
                thinking: String::from("hm"),
                thinking_signature: Some(String::from("reasoning_content")),
                redacted: None,
            };
            tx.patch(index, AssistantContentBlock::Thinking(block.clone()))
                .await
                .ok();
            tx.error(ErrorReason::Error, String::from("boom"))
                .await
                .ok();
            let events: Vec<_> = stream.by_ref().collect().await;
            assert_eq!(events.len(), 4, "{events:?}");
            let message = stream.result().await;
            assert_eq!(
                message.content,
                vec![AssistantContentBlock::Thinking(block)]
            );
        });
    }

    /// Patching a tool call restarts its argument fold from the patched
    /// arguments.
    #[test]
    fn patch_reseeds_tool_call_arguments() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.start().await.ok();
            let mut call = ToolCall {
                id: String::from("c1"),
                name: String::from("read"),
                arguments: serde_json::Map::new(),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            let index = tx.toolcall_start(call.clone()).await.unwrap_or_default();
            tx.toolcall_delta(index, r#"{"stale":"#).await.ok();
            call.name = String::from("grep");
            tx.patch(index, AssistantContentBlock::ToolCall(call))
                .await
                .ok();
            tx.toolcall_delta(index, r#"{"a":1}"#).await.ok();
            tx.toolcall_end(index).await.ok();
            tx.done(DoneReason::ToolUse).await.ok();
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            let Some(AssistantContentBlock::ToolCall(ended)) = message.content.first() else {
                panic!("no tool call: {:?}", message.content);
            };
            assert_eq!(ended.name, "grep");
            assert_eq!(
                serde_json::Value::Object(ended.arguments.clone()),
                json!({ "a": 1 })
            );
        });
    }

    /// A closed text block may be patched: upstream amends finished blocks.
    #[test]
    fn patch_of_closed_block() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            let index = tx.text_start().await.unwrap_or_default();
            let mut block = TextContent {
                text: String::from("hi"),
                text_signature: None,
            };
            tx.text_end(index, block.clone()).await.ok();
            block.text_signature = Some(String::from("sig"));
            tx.patch(index, AssistantContentBlock::Text(block.clone()))
                .await
                .ok();
            tx.done(DoneReason::Stop).await.ok();
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            assert_eq!(message.content, vec![AssistantContentBlock::Text(block)]);
        });
    }

    /// A patch of the wrong kind is a protocol violation.
    #[test]
    fn patch_of_other_kind_terminates_with_error() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.skip_violation_asserts();
            tx.start().await.ok();
            let index = tx.text_start().await.unwrap_or_default();
            let thinking = ThinkingContent {
                thinking: String::new(),
                thinking_signature: None,
                redacted: None,
            };
            tx.patch(index, AssistantContentBlock::Thinking(thinking))
                .await
                .ok();
            tx.done(DoneReason::Stop).await.ok();
            while stream.next().await.is_some() {}
            let message = stream.result().await;
            assert_eq!(message.stop_reason, StopReason::Error);
            assert!(message.error_message.unwrap_or_default().contains("patch"));
        });
    }

    /// `toolcall_arguments` replaces the argument text without an event and
    /// later deltas continue it; `toolcall_fields` keeps it.
    #[test]
    fn toolcall_arguments_and_fields() {
        futures::executor::block_on(async {
            let (mut tx, mut stream) = AssistantStream::channel(base(), 16);
            tx.start().await.ok();
            let call = ToolCall {
                id: String::new(),
                name: String::from("read"),
                arguments: serde_json::Map::new(),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            };
            let index = tx.toolcall_start(call.clone()).await.unwrap_or_default();
            tx.toolcall_arguments(index, r#"{"path":"#).await.ok();
            tx.toolcall_fields(
                index,
                ToolCall {
                    id: String::from("c1"),
                    namespace: Some(String::from("ns")),
                    ..call
                },
            )
            .await
            .ok();
            tx.toolcall_delta(index, r#""a"}"#).await.ok();
            tx.toolcall_end(index).await.ok();
            tx.done(DoneReason::ToolUse).await.ok();
            let events: Vec<_> = stream.by_ref().collect().await;
            // start, toolcall_start, one delta, toolcall_end, done
            assert_eq!(events.len(), 5, "{events:?}");
            let message = stream.result().await;
            let Some(AssistantContentBlock::ToolCall(ended)) = message.content.first() else {
                panic!("no tool call: {:?}", message.content);
            };
            assert_eq!(ended.id, "c1");
            assert_eq!(ended.namespace.as_deref(), Some("ns"));
            assert_eq!(
                serde_json::Value::Object(ended.arguments.clone()),
                json!({ "path": "a" })
            );
        });
    }
}
