// Ported from earendil-works/pi packages/agent/src/agent.ts (MIT).
// Ported from earendil-works/pi packages/agent/src/types.ts (MIT).
//! Stateful agent runtime built on the low-level loop.

#![expect(
    clippy::excessive_nesting,
    reason = "the run state machine mirrors the upstream branching structure"
)]
#![expect(
    clippy::significant_drop_tightening,
    reason = "mutex guards are scoped to mirror the upstream atomic state transitions"
)]

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::{AbortHandle, AbortRegistration, Abortable, BoxFuture, Shared};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::text::{content_text_blocks, js_trim};
use ovo_ai::transcript::{
    create_initial_system_message, get_current_system_message, get_current_system_prompt,
};
use ovo_ai::types::content::{
    ImageContent, StopReason, TextContent, TextOrBlocksWithImages, UserContentBlock,
};
use ovo_ai::types::message::{Message, UserMessage};
use ovo_ai::types::model::{Model, ModelCost, ModelThinkingLevel};
use serde_json::Map;
use tokio_util::sync::CancellationToken;

use crate::agent_loop::{
    AgentEventStream, ContinueError, agent_loop, agent_loop_continue, system_llm_messages,
};
use crate::config::{
    AgentContext, AgentHooks, AgentLoopConfig, NoHooks, QueueMode, RunFailure, StreamFn,
};
use crate::event::AgentEvent;
use crate::message::AgentMessage;
use crate::queue::PendingMessageQueue;
pub use crate::subscribe::{Lagged, Subscription};
use crate::subscribe::{SubscriberState, close_all, push_event};
use crate::tool::{AgentTool, ToolExecutionMode};

/// An awaited run observer (upstream `Agent.subscribe` listener): the run does not advance
/// past an event until `on_event` for it has completed.
pub trait AgentListener: Send + Sync {
    /// Observe one event before the loop continues.
    fn on_event<'a>(&'a self, event: &'a AgentEvent) -> BoxFuture<'a, ()>;
}

/// Runtime-spawn injection used by [`Agent`].
pub trait Spawn: Send + Sync {
    /// Spawn a driver task. The agent never requires tokio directly.
    fn spawn(&self, task: BoxFuture<'static, ()>);
}

impl<F> Spawn for F
where
    F: Fn(BoxFuture<'static, ()>) + Send + Sync,
{
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        self(task);
    }
}

/// Initial agent state.
#[derive(Default)]
#[non_exhaustive]
pub struct AgentInitialState {
    /// Base system prompt.
    pub system_prompt: Option<String>,
    /// Initial model; absent uses the upstream all-`unknown` default.
    pub model: Option<Model>,
    /// Initial thinking level; absent means off.
    pub thinking_level: Option<ModelThinkingLevel>,
    /// Executable tools.
    pub tools: Vec<Arc<dyn AgentTool>>,
    /// Initial transcript.
    pub messages: Vec<AgentMessage>,
}

impl AgentInitialState {
    /// Construct empty initial state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for AgentInitialState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentInitialState")
            .field("system_prompt", &self.system_prompt)
            .field("model", &self.model)
            .field("thinking_level", &self.thinking_level)
            .field("tools", &self.tools.len())
            .field("messages", &self.messages)
            .finish()
    }
}

/// Options for constructing an [`Agent`].
#[non_exhaustive]
pub struct AgentOptions {
    /// Initial state.
    pub initial_state: AgentInitialState,
    /// Provider stream factory.
    pub stream_fn: Arc<dyn StreamFn>,
    /// User hooks. The agent serves steering/follow-up queue methods from
    /// its own queues; user implementations of those two methods are ignored.
    pub hooks: Arc<dyn AgentHooks>,
    /// Stream options passed to every request.
    pub stream_options: SimpleStreamOptions,
    /// Steering queue mode.
    pub steering_mode: QueueMode,
    /// Follow-up queue mode.
    pub follow_up_mode: QueueMode,
    /// Tool execution strategy.
    pub tool_execution: ToolExecutionMode,
    /// Awaited run observer.
    pub listener: Option<Arc<dyn AgentListener>>,
}

impl std::fmt::Debug for AgentOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentOptions")
            .field("initial_state", &self.initial_state)
            .field("stream_options", &self.stream_options)
            .field("steering_mode", &self.steering_mode)
            .field("follow_up_mode", &self.follow_up_mode)
            .field("tool_execution", &self.tool_execution)
            .field("listener", &self.listener.is_some())
            .finish_non_exhaustive()
    }
}

impl AgentOptions {
    /// Construct options with no initial state/hooks and parallel tools.
    #[must_use]
    pub fn new(stream_fn: Arc<dyn StreamFn>) -> Self {
        Self {
            initial_state: AgentInitialState::default(),
            stream_fn,
            hooks: Arc::new(NoHooks),
            stream_options: SimpleStreamOptions::default(),
            steering_mode: QueueMode::OneAtATime,
            follow_up_mode: QueueMode::OneAtATime,
            tool_execution: ToolExecutionMode::Parallel,
            listener: None,
        }
    }
}

/// Point-in-time agent state snapshot.
#[derive(Clone)]
#[non_exhaustive]
pub struct AgentState {
    /// Current replayed system prompt.
    pub system_prompt: String,
    /// Current model.
    pub model: Model,
    /// Thinking level.
    pub thinking_level: ModelThinkingLevel,
    /// Executable tools.
    pub tools: Vec<Arc<dyn AgentTool>>,
    /// Transcript messages.
    pub messages: Vec<AgentMessage>,
    /// Whether a run is active.
    pub is_streaming: bool,
    /// Current streaming message.
    pub streaming_message: Option<AgentMessage>,
    /// Pending tool call ids in insertion order.
    pub pending_tool_calls: Vec<String>,
    /// Last assistant error message.
    pub error_message: Option<String>,
}

impl std::fmt::Debug for AgentState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentState")
            .field("system_prompt", &self.system_prompt)
            .field("model", &self.model)
            .field("thinking_level", &self.thinking_level)
            .field("tools", &self.tools.len())
            .field("messages", &self.messages)
            .field("is_streaming", &self.is_streaming)
            .field("streaming_message", &self.streaming_message)
            .field("pending_tool_calls", &self.pending_tool_calls)
            .field("error_message", &self.error_message)
            .finish()
    }
}

/// Prompt start failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PromptError {
    /// Another run is active.
    #[error(
        "Agent is already processing a prompt. Use steer() or followUp() to queue messages, or wait for completion."
    )]
    AlreadyRunning,
}

/// Continuation failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum AgentContinueError {
    /// Another run is active.
    #[error("Agent is already processing. Wait for completion before continuing.")]
    AlreadyRunning,
    /// There is no non-system message to continue from.
    #[error("No messages to continue from")]
    NoMessages,
    /// The final message is assistant and no queue can continue it.
    #[error("Cannot continue from message role: assistant")]
    LastMessageIsAssistant,
}

/// Reset failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ResetError {
    /// Another run is active.
    #[error("Agent is already processing. Wait for completion before resetting.")]
    AlreadyRunning,
}

struct RunCompletion {
    finish: Mutex<Option<oneshot::Sender<()>>>,
    waiters: Shared<oneshot::Receiver<()>>,
}

impl RunCompletion {
    fn new() -> Self {
        let (sender, receiver) = oneshot::channel();
        Self {
            finish: Mutex::new(Some(sender)),
            waiters: receiver.shared(),
        }
    }
    fn finished() -> Self {
        let (sender, receiver) = oneshot::channel();
        sender.send(()).unwrap_or(());
        Self {
            finish: Mutex::new(None),
            waiters: receiver.shared(),
        }
    }
    fn finish(&self) {
        let sender = self
            .finish
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(sender) = sender {
            sender.send(()).unwrap_or(());
        }
    }
    fn handle(&self) -> RunHandle {
        RunHandle {
            done: self.waiters.clone(),
        }
    }
}

/// A run completion future. It resolves after the run's state is final
/// (`is_streaming` false).
#[derive(Clone)]
pub struct RunHandle {
    done: Shared<oneshot::Receiver<()>>,
}

impl std::fmt::Debug for RunHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("RunHandle").finish_non_exhaustive()
    }
}

impl Future for RunHandle {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().done).poll(cx).map(|_| ())
    }
}

struct ActiveRun {
    token: CancellationToken,
    completion: Arc<RunCompletion>,
    abort: AbortHandle,
}

struct AgentInner {
    messages: Vec<AgentMessage>,
    model: Option<Model>,
    thinking_level: ModelThinkingLevel,
    tools: Vec<Arc<dyn AgentTool>>,
    streaming_message: Option<AgentMessage>,
    pending_tool_calls: Vec<String>,
    error_message: Option<String>,
    session_id: Option<String>,
    tool_execution: ToolExecutionMode,
    steering_queue: PendingMessageQueue,
    follow_up_queue: PendingMessageQueue,
    active: Option<ActiveRun>,
}

impl AgentInner {
    fn effective_model(&self) -> Model {
        self.model.clone().unwrap_or_else(default_model)
    }

    fn snapshot(&self) -> AgentState {
        let llm = system_llm_messages(&self.messages);
        AgentState {
            system_prompt: get_current_system_prompt(&llm),
            model: self.effective_model(),
            thinking_level: self.thinking_level,
            tools: self.tools.clone(),
            messages: self.messages.clone(),
            is_streaming: self.active.is_some(),
            streaming_message: self.streaming_message.clone(),
            pending_tool_calls: self.pending_tool_calls.clone(),
            error_message: self.error_message.clone(),
        }
    }
}

fn default_model() -> Model {
    Model {
        id: String::from("unknown"),
        name: String::from("unknown"),
        api: ovo_ai::types::api::Api::from("unknown"),
        provider: ovo_ai::types::api::ProviderId::from("unknown"),
        base_url: String::new(),
        input: Vec::new(),
        input_limits: None,
        cost: ModelCost {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            image_output: None,
            tiers: None,
            extra: Map::new(),
        },
        headers: None,
        rank: None,
        label: None,
        kind: None,
        reasoning: false,
        thinking_level_map: None,
        prompt_cache: None,
        context_window: 0,
        max_tokens: 0,
        sampling_params: None,
        sampling_params_by_thinking_level: None,
        compat: None,
        extra: Map::new(),
    }
}

#[derive(Clone, Copy)]
enum BatchSource {
    Prompt,
    InitialSteering,
    Steering,
    FollowUp,
}

struct HooksWrapper {
    user: Arc<dyn AgentHooks>,
    inner: Arc<Mutex<AgentInner>>,
    source: Mutex<BatchSource>,
}

impl AgentHooks for HooksWrapper {
    fn convert_to_llm<'a>(&'a self, messages: &'a [AgentMessage]) -> BoxFuture<'a, Vec<Message>> {
        self.user.convert_to_llm(messages)
    }
    fn transform_context<'a>(
        &'a self,
        messages: &'a [AgentMessage],
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<Vec<AgentMessage>>, RunFailure>> {
        self.user.transform_context(messages, signal)
    }
    fn finalize_message<'a>(
        &'a self,
        message: &'a AgentMessage,
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<AgentMessage>, RunFailure>> {
        self.user.finalize_message(message, signal)
    }
    fn get_api_key<'a>(&'a self, provider: &'a str) -> BoxFuture<'a, Option<String>> {
        self.user.get_api_key(provider)
    }
    fn prepare_delivery(&self, message: AgentMessage) -> AgentMessage {
        self.user.prepare_delivery(message)
    }
    fn restore_undelivered(&self, messages: Vec<AgentMessage>) {
        let source = *self
            .source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match source {
            BatchSource::Prompt => {}
            BatchSource::InitialSteering | BatchSource::Steering => {
                inner.steering_queue.requeue_front(messages);
            }
            BatchSource::FollowUp => inner.follow_up_queue.requeue_front(messages),
        }
    }
    fn get_steering_messages(&self) -> BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async {
            let previous = std::mem::replace(
                &mut *self
                    .source
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                BatchSource::Steering,
            );
            if matches!(previous, BatchSource::InitialSteering) {
                return Vec::new();
            }
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .steering_queue
                .drain()
        })
    }
    fn get_follow_up_messages(&self) -> BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async {
            *self
                .source
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = BatchSource::FollowUp;
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .follow_up_queue
                .drain()
        })
    }
    fn before_tool_call<'a>(
        &'a self,
        ctx: crate::config::BeforeToolCallContext<'a>,
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<crate::config::BeforeToolCallResult>> {
        self.user.before_tool_call(ctx, signal)
    }
    fn after_tool_call<'a>(
        &'a self,
        ctx: crate::config::AfterToolCallContext<'a>,
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<crate::config::AfterToolCallResult>> {
        self.user.after_tool_call(ctx, signal)
    }
    fn finish_turn<'a>(
        &'a self,
        turn: crate::config::AgentTurnContext<'a>,
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<crate::config::AgentTurnDecision>> {
        self.user.finish_turn(turn, signal)
    }
    fn prepare_request<'a>(
        &'a self,
        request: crate::config::PrepareRequestContext<'a>,
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<crate::config::AgentRequestUpdate>> {
        self.user.prepare_request(request, signal)
    }
    fn prepare_next_turn<'a>(
        &'a self,
        turn: crate::config::AgentTurnContext<'a>,
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<crate::config::AgentLoopTurnUpdate>, RunFailure>> {
        self.user.prepare_next_turn(turn, signal)
    }
}

/// Stateful agent lifecycle wrapper. Methods take `&self`; share it in an
/// `Arc`. Dropping the agent cancels and aborts any active run.
pub struct Agent {
    inner: Arc<Mutex<AgentInner>>,
    subscribers: Arc<Mutex<HashMap<u64, Arc<Mutex<SubscriberState>>>>>,
    next_subscriber: Mutex<u64>,
    stream_fn: Arc<dyn StreamFn>,
    hooks: Arc<dyn AgentHooks>,
    stream_options: SimpleStreamOptions,
    spawner: Arc<dyn Spawn>,
    listener: Option<Arc<dyn AgentListener>>,
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Agent").finish_non_exhaustive()
    }
}

impl Agent {
    /// Construct an agent.
    #[must_use]
    pub fn new(options: AgentOptions, spawner: Arc<dyn Spawn>) -> Self {
        let initial_session_id = options.stream_options.base.session_id.clone();
        let initial = options.initial_state;
        let mut messages = initial.messages;
        if !matches!(messages.first(), Some(AgentMessage::System(_))) {
            let declarations = initial
                .tools
                .iter()
                .map(|tool| tool.tool().clone())
                .collect::<Vec<_>>();
            if let Some(system) =
                create_initial_system_message(initial.system_prompt.as_deref(), Some(&declarations))
            {
                messages.insert(0, AgentMessage::System(system));
            }
        }
        Self {
            inner: Arc::new(Mutex::new(AgentInner {
                messages,
                model: initial.model,
                thinking_level: initial.thinking_level.unwrap_or(ModelThinkingLevel::Off),
                tools: initial.tools,
                streaming_message: None,
                pending_tool_calls: Vec::new(),
                error_message: None,
                session_id: initial_session_id,
                tool_execution: options.tool_execution,
                steering_queue: PendingMessageQueue::new(options.steering_mode),
                follow_up_queue: PendingMessageQueue::new(options.follow_up_mode),
                active: None,
            })),
            subscribers: Arc::new(Mutex::new(HashMap::new())),
            next_subscriber: Mutex::new(0),
            stream_fn: options.stream_fn,
            hooks: options.hooks,
            stream_options: options.stream_options,
            spawner,
            listener: options.listener,
        }
    }

    /// A snapshot of current state.
    #[must_use]
    pub fn state(&self) -> AgentState {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot()
    }

    /// Transcript messages without replaying the system prompt or cloning
    /// other agent state fields.
    #[must_use]
    pub fn messages(&self) -> Vec<AgentMessage> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .messages
            .clone()
    }

    /// The final transcript message without cloning prefix messages.
    #[must_use]
    pub fn last_message(&self) -> Option<AgentMessage> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .messages
            .last()
            .cloned()
    }

    /// Last nonblank assistant reply without cloning the transcript. A normal
    /// stop ends the search even when the reply contains no text.
    #[must_use]
    pub fn last_assistant_text(&self) -> Option<String> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for message in inner.messages.iter().rev() {
            let AgentMessage::Assistant(reply) = message else {
                continue;
            };
            let text = content_text_blocks(&reply.content, "");
            let trimmed = js_trim(&text);
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
            if reply.stop_reason == StopReason::Stop {
                break;
            }
        }
        None
    }

    /// Transcript size without copying the message history.
    #[must_use]
    pub fn message_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .messages
            .len()
    }

    /// Current thinking level without cloning the full agent state.
    #[must_use]
    pub fn thinking_level(&self) -> ModelThinkingLevel {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .thinking_level
    }

    /// The selected model without copying history or substituting the
    /// placeholder used by standalone agent snapshots before selection.
    #[must_use]
    pub fn selected_model(&self) -> Option<Model> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .model
            .clone()
    }

    /// Replace the model.
    pub fn set_model(&self, model: Model) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .model = Some(model);
    }

    /// Set the thinking level.
    pub fn set_thinking_level(&self, level: ModelThinkingLevel) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .thinking_level = level;
    }

    /// Replace executable tools.
    pub fn set_tools(&self, tools: Vec<Arc<dyn AgentTool>>) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tools = tools;
    }

    /// Replace transcript messages.
    pub fn replace_messages(&self, messages: Vec<AgentMessage>) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .messages = messages;
    }

    /// Set the provider session id.
    pub fn set_session_id(&self, session_id: Option<String>) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .session_id = session_id;
    }

    /// Set tool execution mode.
    pub fn set_tool_execution(&self, mode: ToolExecutionMode) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tool_execution = mode;
    }

    /// Steering queue mode.
    #[must_use]
    pub fn steering_mode(&self) -> QueueMode {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .steering_queue
            .mode()
    }

    /// Set steering queue mode.
    pub fn set_steering_mode(&self, mode: QueueMode) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .steering_queue
            .set_mode(mode);
    }

    /// Follow-up queue mode.
    #[must_use]
    pub fn follow_up_mode(&self) -> QueueMode {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .follow_up_queue
            .mode()
    }

    /// Set follow-up queue mode.
    pub fn set_follow_up_mode(&self, mode: QueueMode) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .follow_up_queue
            .set_mode(mode);
    }

    /// Queue a steering message.
    pub fn steer(&self, message: AgentMessage) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .steering_queue
            .enqueue(message);
    }

    /// Queue a follow-up message.
    pub fn follow_up(&self, message: AgentMessage) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .follow_up_queue
            .enqueue(message);
    }

    /// Clear steering messages.
    pub fn clear_steering_queue(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .steering_queue
            .clear();
    }

    /// Clear follow-up messages.
    pub fn clear_follow_up_queue(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .follow_up_queue
            .clear();
    }

    /// Atomically remove all pending messages, returning steering then
    /// follow-up in FIFO order. A batch already claimed by the driver is
    /// excluded. Both polling modes remain unchanged.
    pub fn clear_all_queues(&self) -> (Vec<AgentMessage>, Vec<AgentMessage>) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            inner.steering_queue.take_all(),
            inner.follow_up_queue.take_all(),
        )
    }

    /// Full pending counts in steering, follow-up order, independent of
    /// polling mode. Both counts exclude batches already claimed by the driver.
    #[must_use]
    pub fn pending_queue_counts(&self) -> (usize, usize) {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (inner.steering_queue.len(), inner.follow_up_queue.len())
    }

    /// Whether either queue contains messages.
    #[must_use]
    pub fn has_queued_messages(&self) -> bool {
        self.pending_queue_counts() != (0, 0)
    }

    /// Preview the messages selected for the next turn without consuming them.
    #[must_use]
    pub fn peek_queued_messages(&self) -> Vec<AgentMessage> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let steering = inner.steering_queue.peek();
        if steering.is_empty() {
            inner.follow_up_queue.peek()
        } else {
            steering
        }
    }

    /// Active run cancellation token.
    #[must_use]
    pub fn signal(&self) -> Option<CancellationToken> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            .as_ref()
            .map(|active| active.token.clone())
    }

    /// Cancel the active run, if any. Calling it without a run is a no-op.
    pub fn abort(&self) {
        if let Some(active) = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            .as_ref()
        {
            active.token.cancel();
        }
    }

    /// Resolve when the current run finishes; already ready when idle.
    #[must_use]
    pub fn wait_for_idle(&self) -> RunHandle {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.active.as_ref().map_or_else(
            || RunCompletion::finished().handle(),
            |active| active.completion.handle(),
        )
    }

    /// Clear conversation state and queues while retaining the replayed system baseline.
    ///
    /// # Errors
    /// Returns [`ResetError::AlreadyRunning`] while a run is active.
    pub fn reset(&self) -> Result<(), ResetError> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.active.is_some() {
            return Err(ResetError::AlreadyRunning);
        }
        let llm = system_llm_messages(&inner.messages);
        inner.messages = get_current_system_message(&llm)
            .map_or_else(Vec::new, |system| vec![AgentMessage::System(system)]);
        inner.streaming_message = None;
        inner.pending_tool_calls.clear();
        inner.error_message = None;
        inner.follow_up_queue.clear();
        inner.steering_queue.clear();
        Ok(())
    }

    /// Start a prompt run.
    ///
    /// # Errors
    /// Returns [`PromptError::AlreadyRunning`] when another run is active.
    pub fn prompt(&self, messages: Vec<AgentMessage>) -> Result<RunHandle, PromptError> {
        self.start_prompt(messages, BatchSource::Prompt)
    }

    /// Start a prompt from text and optional images.
    ///
    /// # Errors
    /// Returns [`PromptError::AlreadyRunning`] when another run is active.
    pub fn prompt_text(
        &self,
        text: &str,
        images: Vec<ImageContent>,
    ) -> Result<RunHandle, PromptError> {
        let mut content = vec![UserContentBlock::Text(TextContent {
            text: text.to_owned(),
            text_signature: None,
        })];
        content.extend(images.into_iter().map(UserContentBlock::Image));
        self.prompt(vec![AgentMessage::User(UserMessage {
            content: TextOrBlocksWithImages::Blocks(content),
            timestamp: wall_clock_ms(),
        })])
    }

    /// Continue from the current transcript.
    ///
    /// An assistant tail drains one steering batch (run with the initial
    /// steering poll skipped), else one follow-up batch. Without either batch
    /// it is an error. Other tails continue the context in place.
    ///
    /// # Errors
    /// See [`AgentContinueError`].
    pub fn continue_run(&self) -> Result<RunHandle, AgentContinueError> {
        {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.active.is_some() {
                return Err(AgentContinueError::AlreadyRunning);
            }
            let last = inner.messages.last().cloned();
            if last.is_none()
                || inner
                    .messages
                    .iter()
                    .all(|message| matches!(message, AgentMessage::System(_)))
            {
                return Err(AgentContinueError::NoMessages);
            }
            if matches!(last, Some(AgentMessage::Assistant(_))) {
                let steering = inner.steering_queue.drain();
                if !steering.is_empty() {
                    drop(inner);
                    if let Ok(handle) =
                        self.start_prompt(steering.clone(), BatchSource::InitialSteering)
                    {
                        return Ok(handle);
                    }
                    self.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .steering_queue
                        .requeue_front(steering);
                    return Err(AgentContinueError::AlreadyRunning);
                }
                let followups = inner.follow_up_queue.drain();
                if !followups.is_empty() {
                    drop(inner);
                    if let Ok(handle) = self.start_prompt(followups.clone(), BatchSource::FollowUp)
                    {
                        return Ok(handle);
                    }
                    self.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .follow_up_queue
                        .requeue_front(followups);
                    return Err(AgentContinueError::AlreadyRunning);
                }
                return Err(AgentContinueError::LastMessageIsAssistant);
            }
        }
        self.start_continuation()
    }

    /// Subscribe to run events. Events emitted before subscribing are not replayed.
    #[must_use]
    pub fn subscribe(&self, capacity: usize) -> Subscription {
        let state = Arc::new(Mutex::new(SubscriberState::new(capacity)));
        let id = {
            let mut next = self
                .next_subscriber
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let id = *next;
            *next += 1;
            id
        };
        self.subscribers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, Arc::clone(&state));
        Subscription {
            id,
            state,
            registry: Arc::downgrade(&self.subscribers),
        }
    }

    fn start_prompt(
        &self,
        messages: Vec<AgentMessage>,
        source: BatchSource,
    ) -> Result<RunHandle, PromptError> {
        let PreparedRun {
            context,
            config,
            token,
            completion,
            registration,
        } = self.prepare_run(source)?;
        let stream = agent_loop(
            messages,
            context,
            config,
            token,
            Arc::clone(&self.stream_fn),
        );
        let handle = completion.handle();
        self.spawn_prepared(completion, registration, stream);
        Ok(handle)
    }

    fn start_continuation(&self) -> Result<RunHandle, AgentContinueError> {
        let PreparedRun {
            context,
            config,
            token,
            completion,
            registration,
        } = self
            .prepare_run(BatchSource::Prompt)
            .map_err(|_| AgentContinueError::AlreadyRunning)?;
        let stream = match agent_loop_continue(context, config, token, Arc::clone(&self.stream_fn))
        {
            Ok(stream) => stream,
            Err(error) => {
                let mut inner = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner.active = None;
                return Err(match error {
                    ContinueError::NoMessages => AgentContinueError::NoMessages,
                    ContinueError::LastMessageIsAssistant => {
                        AgentContinueError::LastMessageIsAssistant
                    }
                });
            }
        };
        let handle = completion.handle();
        self.spawn_prepared(completion, registration, stream);
        Ok(handle)
    }

    fn loop_config(
        &self,
        model: Model,
        thinking_level: ModelThinkingLevel,
        session_id: Option<String>,
        tool_execution: ToolExecutionMode,
        source: BatchSource,
    ) -> AgentLoopConfig {
        let mut stream_options = self.stream_options.clone();
        stream_options.reasoning = thinking_level.thinking();
        stream_options.base.session_id = session_id;
        AgentLoopConfig {
            model,
            stream_options,
            tool_execution,
            hooks: Arc::new(HooksWrapper {
                user: Arc::clone(&self.hooks),
                inner: Arc::clone(&self.inner),
                source: Mutex::new(source),
            }),
        }
    }
}

struct FinishDriver {
    inner: Arc<Mutex<AgentInner>>,
    completion: Arc<RunCompletion>,
}

impl Drop for FinishDriver {
    fn drop(&mut self) {
        {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.streaming_message = None;
            inner.pending_tool_calls.clear();
            inner.active = None;
        }
        // Signaled after the state cleanup and outside the lock so the
        // resolved waiters observe the settled state and a re-entrant wake
        // cannot deadlock against the state mutex.
        self.completion.finish();
    }
}

struct PreparedRun {
    context: AgentContext,
    config: AgentLoopConfig,
    token: CancellationToken,
    completion: Arc<RunCompletion>,
    registration: AbortRegistration,
}

impl Agent {
    fn prepare_run(&self, source: BatchSource) -> Result<PreparedRun, PromptError> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.active.is_some() {
            return Err(PromptError::AlreadyRunning);
        }
        inner.streaming_message = None;
        inner.error_message = None;
        let context = AgentContext::new(inner.messages.clone(), inner.tools.clone());
        let config = self.loop_config(
            inner.effective_model(),
            inner.thinking_level,
            inner.session_id.clone(),
            inner.tool_execution,
            source,
        );
        let token = CancellationToken::new();
        let completion = Arc::new(RunCompletion::new());
        let (abort, registration) = AbortHandle::new_pair();
        let prepared = PreparedRun {
            context,
            config,
            token: token.clone(),
            completion: Arc::clone(&completion),
            registration,
        };
        // Insert the active run before spawning so a fast run cannot complete
        // into a not-yet-active window.
        inner.active = Some(ActiveRun {
            token,
            completion,
            abort,
        });
        Ok(prepared)
    }

    fn spawn_prepared(
        &self,
        completion: Arc<RunCompletion>,
        registration: AbortRegistration,
        stream: AgentEventStream,
    ) {
        let inner = Arc::clone(&self.inner);
        let subscribers = Arc::clone(&self.subscribers);
        let driver_inner = Arc::clone(&inner);
        let listener = self.listener.clone();
        let driver = async move {
            let mut stream = stream;
            while let Some((event, taken)) = stream.next_rendezvous().await {
                reduce_event(&driver_inner, &event);
                if let Some(listener) = &listener {
                    listener.on_event(&event).await;
                }
                fanout(&subscribers, &event);
                taken.send(()).unwrap_or(());
            }
        };
        let task = Abortable::new(Box::pin(driver), registration);
        // Constructed outside the task so dropping the task future itself —
        // before or after its first poll — still releases the run.
        let finish = FinishDriver { inner, completion };
        self.spawner.spawn(Box::pin(async move {
            let _finish = finish;
            match task.await {
                Ok(()) | Err(_) => {}
            }
        }));
    }
}

fn wall_clock_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(i64::MAX)
}

fn reduce_event(inner: &Arc<Mutex<AgentInner>>, event: &AgentEvent) {
    let mut inner = inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match event {
        AgentEvent::MessageStart { message } | AgentEvent::MessageUpdate { message, .. } => {
            inner.streaming_message = Some(message.clone());
        }
        AgentEvent::MessageEnd { message } => {
            inner.streaming_message = None;
            inner.messages.push(message.clone());
        }
        AgentEvent::ToolExecutionStart { tool_call_id, .. } => {
            if !inner.pending_tool_calls.contains(tool_call_id) {
                inner.pending_tool_calls.push(tool_call_id.clone());
            }
        }
        AgentEvent::ToolExecutionEnd { tool_call_id, .. } => {
            inner.pending_tool_calls.retain(|id| id != tool_call_id);
        }
        AgentEvent::TurnEnd { message, .. } => {
            if let AgentMessage::Assistant(message) = message
                && let Some(error) = &message.error_message
            {
                inner.error_message = Some(error.clone());
            }
        }
        AgentEvent::AgentEnd { .. } => {
            inner.streaming_message = None;
        }
        AgentEvent::AgentStart | AgentEvent::TurnStart | AgentEvent::ToolExecutionUpdate { .. } => {
        }
    }
}

type SubscriberRegistry = Arc<Mutex<HashMap<u64, Arc<Mutex<SubscriberState>>>>>;

fn fanout(subscribers: &SubscriberRegistry, event: &AgentEvent) {
    let states = subscribers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .values()
        .cloned()
        .collect::<Vec<_>>();
    for state in states {
        push_event(&state, event);
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        let active = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            .take();
        if let Some(active) = active {
            active.token.cancel();
            active.abort.abort();
        }
        close_all(&self.subscribers);
    }
}
