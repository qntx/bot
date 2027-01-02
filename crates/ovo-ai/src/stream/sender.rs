//! The producer half of `AssistantStream::channel` and its protocol state.

use std::sync::{Arc, OnceLock};

use tokio::sync::mpsc;

#[cfg(feature = "http")]
use crate::auth::redact::CredentialRedactor;
use crate::stream::event::{AssistantMessageEvent, DoneReason, ErrorReason};
#[cfg(feature = "http")]
use crate::stream::publication::{CredentialPublication, TerminalDiagnostic, classify};
use crate::types::content::{
    AssistantContentBlock, StopReason, TextContent, ThinkingContent, ToolCall,
};
use crate::types::deferred::DeferredHandle;
use crate::types::diagnostic::AssistantMessageDiagnostic;
use crate::types::message::{AssistantMessage, ErrorClassification};
use crate::types::usage::Usage;

#[derive(Debug)]
/// A field mutation of the live message (no wire event).
#[non_exhaustive]
pub enum Metadata {
    /// Token usage and cost.
    Usage(Usage),
    /// Provider response id.
    ResponseId(String),
    /// Provider response model id.
    ResponseModel(String),
    /// Provider-specific thinking level.
    ProviderThinkingLevel(String),
    /// Raw provider stop reason.
    RawStopReason(String),
    /// Whether the provider ended the turn.
    EndTurn(bool),
    /// Provider diagnostics record.
    Diagnostic(AssistantMessageDiagnostic),
    /// A deferred tool call handle.
    Deferred(DeferredHandle),
    /// Unix timestamp in milliseconds (upstream faux's aborted message stamps
    /// `Date.now()`).
    Timestamp(i64),
}

/// The receiving half is gone.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("stream closed")]
pub struct StreamClosed;

/// Queue item: wire events plus metadata mutations, mirroring upstream's
/// live `output` object (fields set between events are visible on it).
#[derive(Debug)]
pub(crate) enum Item {
    Event(AssistantMessageEvent, Option<ErrorClassification>),
    DeferredTerminal {
        message: Box<AssistantMessage>,
        timing: Arc<OnceLock<Option<u64>>>,
        event: AssistantMessageEvent,
    },
    Meta(Metadata),
    #[cfg(feature = "http")]
    ClearResponseId,
    #[cfg(feature = "http")]
    Snapshot(tokio::sync::oneshot::Sender<AssistantMessage>),
    /// Authoritative block fields (signatures, tool-call id/name, initial
    /// arguments) which the wire events do not carry — upstream assigns
    /// them to the live `output` object between events.
    Patch {
        index: usize,
        block: AssistantContentBlock,
    },
    /// Replace the live message wholesale (no wire event).
    Replace(Box<AssistantMessage>),
    /// `toolcall_start`: the consumer puts the call on its live block before
    /// yielding the event, like upstream pushing the block before `partial`.
    ToolcallStart {
        index: usize,
        call: ToolCall,
    },
    /// Provider `replace` restart or field-less assignment: the consumer's
    /// fold restarts from `text` (upstream assigns `block.arguments`
    /// directly).
    ToolcallReset {
        index: usize,
        text: String,
    },
    /// `toolcall_end`: the consumer's fold finishes the call and emits the
    /// public `toolcall_end` event (arguments parsed exactly once, there).
    ToolcallEnd {
        index: usize,
    },
    /// `toolcall_fields`: set the open call's non-argument fields; the
    /// consumer's parser keeps the text streamed so far.
    ToolcallFields {
        index: usize,
        call: ToolCall,
    },
    /// `toolcall_replace`: the consumer feeds `text` to its fold —
    /// `Continued` emits a `toolcall_delta`, `Restarted` silently resets.
    ToolcallReplace {
        index: usize,
        text: String,
    },
}

/// The producer half of `AssistantStream::channel`.
///
/// Adapter code calls its methods and they emit the wire events. Ordering
/// invariants (`start` once, blocks end once, deltas only for open blocks,
/// nothing after the terminal event) are enforced by `debug_assert!` in
/// debug builds; in release builds a violation terminates the stream as
/// `stopReason: error` with an `errorMessage` describing the violation.
///
/// # Echoed credentials
///
/// Before publishing events, partials or results, the HTTP chat adapters
/// mask echoes in error messages, response metadata, raw stop reasons and
/// diagnostics, including provider-supplied keys. Each request uses its
/// final `authorization`, `api-key`, `x-api-key`, `x-goog-api-key` and
/// `cf-aig-authorization` values, other [credential headers](crate::auth::is_credential_header)
/// and selected proxy credentials. This covers trimmed values, bearer and Basic
/// tokens, form encoding and JSON string escaping. For pi-messages, Google
/// Interactions and Codex it includes both the prepared value and the UTF-8
/// interpretation of the transmitted bytes. Codex treats all final request
/// headers as confidential. Codex and Google Interactions omit replay
/// signatures containing echoes. Google Interactions also rejects unsafe tool
/// identities. Anthropic, Gemini and Vertex also protect response callbacks
/// and provider-event metadata, including Fetch byte strings, normalized
/// header names and rounded decimal echoes. Generated content and the
/// original values used for protocol decisions are unchanged.
///
/// A field or key becomes `<redacted>` if different credentials overlap,
/// decoding escapes reveals a remaining match, the string still changes
/// after eight levels, or JSON or Rust `Debug` escaping would reproduce a
/// credential. Fixed diagnostic envelope keys keep their protocol names.
#[derive(Debug)]
pub struct AssistantStreamSender {
    sender: mpsc::Sender<Item>,
    #[cfg(feature = "http")]
    publication: CredentialPublication,
    started: bool,
    terminated: bool,
    next_index: usize,
    /// The kind of every started block, by content index.
    kinds: Vec<BlockKind>,
    open: Vec<(usize, BlockKind)>,
    violation: Option<String>,
    terminal_class: Option<ErrorClassification>,
    /// Debug builds `debug_assert!` on protocol violations; tests disable
    /// the assertion to exercise the release path.
    assert_violations: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockKind {
    Text,
    Thinking,
    ToolCall,
}

impl AssistantStreamSender {
    /// The producer half of a new channel.
    pub(crate) const fn new(sender: mpsc::Sender<Item>) -> Self {
        Self {
            sender,
            #[cfg(feature = "http")]
            publication: CredentialPublication::new(CredentialRedactor::unconfigured()),
            started: false,
            terminated: false,
            next_index: 0,
            kinds: Vec::new(),
            open: Vec::new(),
            violation: None,
            terminal_class: None,
            assert_violations: cfg!(debug_assertions),
        }
    }

    #[cfg(feature = "http")]
    pub(crate) fn set_request_headers(&mut self, headers: &crate::http::headers::ProviderHeaders) {
        self.publication = CredentialPublication::new(headers.into());
    }

    #[cfg(feature = "http")]
    pub(crate) fn bind_provider(&mut self, post: &crate::http::client::PreparedPost) {
        self.publication = CredentialPublication::provider(post.credentials());
    }

    #[cfg(feature = "http")]
    pub(crate) fn bind_credentials(&mut self, redactor: CredentialRedactor) {
        self.publication = CredentialPublication::provider(redactor);
    }

    #[cfg(feature = "http")]
    pub(crate) const fn publication(&self) -> &CredentialPublication {
        &self.publication
    }

    #[cfg(feature = "http")]
    pub(crate) const fn redactor(&self) -> &CredentialRedactor {
        &self.publication.matcher
    }

    #[cfg(feature = "http")]
    pub(crate) const fn redactor_mut(&mut self) -> &mut CredentialRedactor {
        &mut self.publication.matcher
    }

    #[cfg(feature = "http")]
    pub(crate) const fn started(&self) -> bool {
        self.started
    }

    #[cfg(feature = "http")]
    pub(crate) const fn has_blocks(&self) -> bool {
        self.next_index != 0
    }

    /// Discard an abandoned attempt's ID in queue order, before the next
    /// attempt can publish metadata or request a snapshot.
    #[cfg(feature = "http")]
    pub(crate) async fn clear_response_id(&mut self) -> Result<(), StreamClosed> {
        self.send(Item::ClearResponseId).await
    }

    /// Read the consumer's fold after all preceding patches, including when
    /// lazy forwarding puts another queue between us and the accumulator.
    #[cfg(feature = "http")]
    pub(crate) async fn snapshot(&mut self) -> Result<AssistantMessage, StreamClosed> {
        let (reply, snapshot) = tokio::sync::oneshot::channel();
        self.send(Item::Snapshot(reply)).await?;
        snapshot.await.map_err(|_| StreamClosed)
    }

    /// Non-async send for pre-filled channels (`AssistantStream::failed`):
    /// the fresh channel always has capacity, so a failure is impossible
    /// in practice and simply drops the item.
    pub(crate) fn try_send_item(&self, item: Item) {
        // Ignored deliberately: a full channel only means the consumer is
        // already gone, and the consumer folds whatever arrived.
        self.sender.try_send(item).ok();
    }

    async fn send(&mut self, item: Item) -> Result<(), StreamClosed> {
        #[cfg(feature = "http")]
        let item = self.publication.item(item);
        self.enqueue(item).await
    }

    #[cfg(feature = "http")]
    pub(crate) async fn terminal(
        mut self,
        reason: ErrorReason,
        diagnostic: TerminalDiagnostic,
    ) -> Result<(), StreamClosed> {
        self.enqueue(diagnostic.into_error(reason)).await
    }

    #[cfg(feature = "http")]
    pub(crate) async fn strict_fallback(
        &mut self,
        diagnostic: TerminalDiagnostic,
    ) -> Result<(), StreamClosed> {
        self.enqueue(diagnostic.into_strict_fallback()).await
    }

    #[cfg(feature = "http")]
    pub(crate) async fn thread_fallback(
        &mut self,
        diagnostic: TerminalDiagnostic,
        reason: String,
    ) -> Result<(), StreamClosed> {
        self.enqueue(diagnostic.into_thread_fallback(reason)).await
    }

    #[cfg(feature = "http")]
    pub(crate) async fn input_transformations(
        &mut self,
        entries: Vec<serde_json::Value>,
    ) -> Result<(), StreamClosed> {
        let item = self.publication.input_transformations(entries);
        self.enqueue(item).await
    }

    /// All published items share the same ordering and close checks.
    async fn enqueue(&mut self, item: Item) -> Result<(), StreamClosed> {
        if self.terminated {
            return Err(StreamClosed);
        }
        if let Some(violation) = self.violation.take() {
            self.sender
                .send(Item::Event(
                    AssistantMessageEvent::Error {
                        reason: ErrorReason::Error,
                        error_message: violation,
                    },
                    None,
                ))
                .await
                .ok();
            self.terminated = true;
            return Ok(());
        }
        self.sender.send(item).await.map_err(|_| StreamClosed)
    }

    /// Adapters that must sanitize before truncating or assembling a
    /// diagnostic supply the original terminal error here, never its bytes
    /// to the channel. Ordinary errors are classified during publication.
    #[cfg(feature = "http")]
    pub(crate) fn classify_terminal(&mut self, original: &str) {
        self.set_terminal_class(classify(original));
    }

    /// Bounded readers supply their decision without retaining the response text.
    #[cfg(feature = "http")]
    pub(crate) const fn set_terminal_class(&mut self, class: ErrorClassification) {
        self.terminal_class = Some(class);
    }

    async fn emit(&mut self, event: AssistantMessageEvent) -> Result<(), StreamClosed> {
        let class = if matches!(event, AssistantMessageEvent::Error { .. }) {
            self.terminal_class.take()
        } else {
            None
        };
        self.send(Item::Event(event, class)).await
    }

    /// Record an ordering violation: `debug_assert!` in debug builds, and in
    /// release the next emit sends a terminal `error` event instead.
    fn check(&mut self, ok: bool, what: &str) {
        if ok {
            return;
        }
        debug_assert!(!self.assert_violations, "stream protocol violation: {what}");
        self.violation = Some(format!("stream protocol violation: {what}"));
    }

    /// The response has started; call once.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn start(&mut self) -> Result<(), StreamClosed> {
        self.check(!self.started, "start() called twice");
        self.started = true;
        self.emit(AssistantMessageEvent::Start).await
    }

    /// Open a text block; returns its content index.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn text_start(&mut self) -> Result<usize, StreamClosed> {
        let index = self.open_block(BlockKind::Text);
        self.emit(AssistantMessageEvent::TextStart {
            content_index: index,
        })
        .await?;
        Ok(index)
    }

    /// Open a thinking block; returns its content index.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn thinking_start(&mut self) -> Result<usize, StreamClosed> {
        let index = self.open_block(BlockKind::Thinking);
        self.emit(AssistantMessageEvent::ThinkingStart {
            content_index: index,
        })
        .await?;
        Ok(index)
    }

    /// Open a thinking block whose authoritative initial fields are already
    /// visible in `partial()` when the public `thinking_start` event is
    /// yielded (upstream assigns them before pushing that event).
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    #[cfg(feature = "http")]
    pub(crate) async fn thinking_start_with(
        &mut self,
        block: ThinkingContent,
    ) -> Result<usize, StreamClosed> {
        let index = self.open_block(BlockKind::Thinking);
        self.patch_block(index, AssistantContentBlock::Thinking(block))
            .await?;
        self.emit(AssistantMessageEvent::ThinkingStart {
            content_index: index,
        })
        .await?;
        Ok(index)
    }

    fn open_block(&mut self, kind: BlockKind) -> usize {
        self.check(self.started, "block start before start()");
        let index = self.next_index;
        self.next_index += 1;
        self.kinds.push(kind);
        self.open.push((index, kind));
        index
    }

    /// Append `delta` to the open text block at `index`.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn text_delta(&mut self, index: usize, delta: &str) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::Text),
            "text_delta for a non-open text block",
        );
        self.emit(AssistantMessageEvent::TextDelta {
            content_index: index,
            delta: delta.to_owned(),
        })
        .await
    }

    /// Close the text block at `index` with its authoritative block
    /// (carrying `textSignature`); the event carries only the text.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn text_end(&mut self, index: usize, block: TextContent) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::Text),
            "text_end for a non-open text block",
        );
        self.close(index);
        let content = block.text.clone();
        self.patch_block(index, AssistantContentBlock::Text(block))
            .await?;
        self.emit(AssistantMessageEvent::TextEnd {
            content_index: index,
            content,
        })
        .await
    }

    /// Append `delta` to the open thinking block at `index`.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn thinking_delta(&mut self, index: usize, delta: &str) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::Thinking),
            "thinking_delta for a non-open thinking block",
        );
        self.emit(AssistantMessageEvent::ThinkingDelta {
            content_index: index,
            delta: delta.to_owned(),
        })
        .await
    }

    /// Close the thinking block at `index` (carrying `thinkingSignature`);
    /// the event carries only the thinking text.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn thinking_end(
        &mut self,
        index: usize,
        block: ThinkingContent,
    ) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::Thinking),
            "thinking_end for a non-open thinking block",
        );
        self.close(index);
        let content = block.thinking.clone();
        self.patch_block(index, AssistantContentBlock::Thinking(block))
            .await?;
        self.emit(AssistantMessageEvent::ThinkingEnd {
            content_index: index,
            content,
        })
        .await
    }

    /// Open a tool-call block with the call's id, name and any initial
    /// arguments; the consumer's `partial()` carries them when the
    /// `toolcall_start` event is yielded. Returns the content index.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn toolcall_start(&mut self, call: ToolCall) -> Result<usize, StreamClosed> {
        let index = self.open_block(BlockKind::ToolCall);
        self.send(Item::ToolcallStart { index, call }).await?;
        Ok(index)
    }

    /// Set the authoritative fields of the block at `index` without a wire
    /// event, like upstream assigning to a live `output` block: a text or
    /// thinking block may already be closed, a tool call must be open and
    /// its argument fold restarts, with the patched arguments preserved
    /// when no further argument text follows.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn patch(
        &mut self,
        index: usize,
        block: AssistantContentBlock,
    ) -> Result<(), StreamClosed> {
        let kind = match &block {
            AssistantContentBlock::Text(_) => BlockKind::Text,
            AssistantContentBlock::Thinking(_) => BlockKind::Thinking,
            AssistantContentBlock::ToolCall(_) => BlockKind::ToolCall,
        };
        let valid = if kind == BlockKind::ToolCall {
            self.is_open(index, kind)
        } else {
            self.kinds.get(index) == Some(&kind)
        };
        self.check(
            valid,
            "patch for a block that is not a started block of its kind",
        );
        self.patch_block(index, block).await
    }

    /// Append argument text to the open tool call at `index`.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn toolcall_delta(&mut self, index: usize, delta: &str) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::ToolCall),
            "toolcall_delta for a non-open tool call",
        );
        self.emit(AssistantMessageEvent::ToolcallDelta {
            content_index: index,
            delta: delta.to_owned(),
        })
        .await
    }

    /// Set the open tool call's id, name, thought signature and namespace
    /// from `fields` (its arguments are ignored), keeping the arguments
    /// streamed so far: upstream assigning those fields on the live block.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn toolcall_fields(
        &mut self,
        index: usize,
        fields: ToolCall,
    ) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::ToolCall),
            "toolcall_fields for a non-open tool call",
        );
        self.send(Item::ToolcallFields {
            index,
            call: fields,
        })
        .await
    }

    /// Replace the open tool call's argument text with `text` without a
    /// wire event, like upstream assigning `block.arguments` from a parser
    /// it fed directly.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn toolcall_arguments(
        &mut self,
        index: usize,
        text: &str,
    ) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::ToolCall),
            "toolcall_arguments for a non-open tool call",
        );
        self.send_item(Item::ToolcallReset {
            index,
            text: text.to_owned(),
        })
        .await
    }

    /// Send authoritative block fields (no wire event); the consumer folds
    /// them into `partial()` like upstream's live `output` assignments.
    async fn patch_block(
        &mut self,
        index: usize,
        block: AssistantContentBlock,
    ) -> Result<(), StreamClosed> {
        self.send(Item::Patch { index, block }).await
    }

    /// Provider sent its complete argument text: emits a `toolcall_delta`
    /// with the missing piece, or nothing when the text restarted from the
    /// beginning (mirrors upstream adapters' `replace` handling).
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn toolcall_replace(&mut self, index: usize, text: &str) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::ToolCall),
            "toolcall_replace for a non-open tool call",
        );
        self.send(Item::ToolcallReplace {
            index,
            text: text.to_owned(),
        })
        .await
    }

    /// Disable the debug assertion on ordering violations so tests can
    /// exercise the release-path error termination.
    #[cfg(test)]
    pub(crate) const fn skip_violation_asserts(&mut self) {
        self.assert_violations = false;
    }

    /// Close the tool call at `index`: `finish()` supplies the final
    /// arguments and `argumentsError`.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn toolcall_end(&mut self, index: usize) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::ToolCall),
            "toolcall_end for a non-open tool call",
        );
        self.close(index);
        self.send_item(Item::ToolcallEnd { index }).await
    }

    /// Close the tool call at `index` with the provider-supplied complete
    /// call. Unlike `toolcall_end`, the supplied call — not the accumulated
    /// argument text — is authoritative.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    #[cfg(feature = "http")]
    pub(crate) async fn toolcall_end_direct(
        &mut self,
        index: usize,
        call: ToolCall,
    ) -> Result<(), StreamClosed> {
        self.check(
            self.is_open(index, BlockKind::ToolCall),
            "toolcall_end for a non-open tool call",
        );
        self.close(index);
        self.emit(AssistantMessageEvent::ToolcallEnd {
            content_index: index,
            tool_call: call,
        })
        .await
    }

    /// Replace the live message with one the adapter built itself, without a
    /// wire event. No block may be open; the replacement's content length
    /// becomes the next content index. Upstream faux uses this for its
    /// partial template (`{ ...message, content: [], stopReason: "pending" }`)
    /// and its terminal error messages.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn replace(&mut self, message: AssistantMessage) -> Result<(), StreamClosed> {
        self.check(!self.terminated, "replace() after a terminal event");
        self.check(self.open.is_empty(), "replace() while a block is open");
        self.next_index = message.content.len();
        self.kinds = message
            .content
            .iter()
            .map(|block| match block {
                AssistantContentBlock::Text(_) => BlockKind::Text,
                AssistantContentBlock::Thinking(_) => BlockKind::Thinking,
                AssistantContentBlock::ToolCall(_) => BlockKind::ToolCall,
            })
            .collect();
        self.send(Item::Replace(Box::new(message))).await
    }

    /// Replace the live message even when a provider stream ended in the
    /// middle of an open block, then emit the terminal error. This bypasses
    /// `replace`'s no-open-blocks rule because a read failure can interrupt
    /// a delta; the terminal event ends the stream immediately afterwards.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    #[cfg(feature = "http")]
    pub(crate) async fn replace_then_error(
        mut self,
        message: AssistantMessage,
        reason: ErrorReason,
        error_message: String,
    ) -> Result<(), StreamClosed> {
        self.send_item(Item::Replace(Box::new(message))).await?;
        self.error(reason, error_message).await
    }

    /// Mutate a non-event field of the message (usage, response id, …).
    /// Produces no wire event; like upstream's live `output` object it is
    /// visible in `partial()` from the next event on.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn metadata(&mut self, metadata: Metadata) -> Result<(), StreamClosed> {
        self.send(Item::Meta(metadata)).await
    }

    /// Forward a channel `Item` unchanged — `AssistantStream::forward`'s
    /// pass-through for lazy `Models` dispatch.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone or the stream
    /// already terminated.
    pub(crate) async fn send_item(&mut self, item: Item) -> Result<(), StreamClosed> {
        self.send(item).await
    }

    /// Finish with a full message. For a shared deferred response, forward
    /// the snapshot, timing decision and terminal event as one queue item.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn finish_message(
        mut self,
        mut message: AssistantMessage,
        timing: Option<Arc<OnceLock<Option<u64>>>>,
    ) -> Result<(), StreamClosed> {
        let done = |reason| AssistantMessageEvent::Done { reason };
        let event = match message.stop_reason {
            StopReason::Error | StopReason::Aborted => AssistantMessageEvent::Error {
                reason: if message.stop_reason == StopReason::Aborted {
                    ErrorReason::Aborted
                } else {
                    ErrorReason::Error
                },
                error_message: message.error_message.get_or_insert_default().clone(),
            },
            StopReason::Length => done(DoneReason::Length),
            StopReason::ToolUse => done(DoneReason::ToolUse),
            StopReason::Deferred => done(DoneReason::Deferred),
            StopReason::Stop => done(DoneReason::Stop),
            StopReason::Pending => {
                return self
                    .error(
                        ErrorReason::Error,
                        String::from("Expected a terminal message"),
                    )
                    .await;
            }
        };
        if let Some(timing) = timing {
            self.check(
                self.open.is_empty(),
                "finish_message() while a block is open",
            );
            self.send(Item::DeferredTerminal {
                message: Box::new(message),
                timing,
                event,
            })
            .await
        } else {
            self.replace(message).await?;
            self.emit(event).await
        }
    }

    /// Terminal: the response finished normally.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn done(mut self, reason: DoneReason) -> Result<(), StreamClosed> {
        self.check(!self.terminated, "done() after a terminal event");
        if self.terminated {
            return Err(StreamClosed);
        }
        self.emit(AssistantMessageEvent::Done { reason }).await
    }

    /// Terminal: the response failed or was aborted.
    /// # Errors
    /// Returns `Err(StreamClosed)` when the consumer is gone.
    pub async fn error(
        mut self,
        reason: ErrorReason,
        error_message: String,
    ) -> Result<(), StreamClosed> {
        self.check(!self.terminated, "error() after a terminal event");
        if self.terminated {
            return Err(StreamClosed);
        }
        self.emit(AssistantMessageEvent::Error {
            reason,
            error_message,
        })
        .await
    }

    fn is_open(&self, index: usize, kind: BlockKind) -> bool {
        self.open.iter().any(|(i, k)| *i == index && *k == kind)
    }

    fn close(&mut self, index: usize) {
        self.open.retain(|(i, _)| *i != index);
    }
}
