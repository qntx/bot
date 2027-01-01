// Ported from earendil-works/pi packages/agent/src/agent-loop.ts (MIT).
//! The low-level tool-calling agent loop.
//!
//! Rendezvous between the loop future and [`AgentEventStream`]:
//! `Emitter::emit` completes only after the consumer takes that event, and
//! the loop future is polled only from the stream, so the loop never runs
//! ahead of its consumer. `Agent` holds the rendezvous across its awaited
//! listener before acknowledging the event, which is upstream's
//! `await emit(event)` listener ordering for hook calls and
//! steering/follow-up polling. The channel is unbounded only nominally:
//! each emitting task has at most one event in flight because it waits for
//! that event to be acknowledged.

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};

use futures::Stream;
use futures::channel::{mpsc, oneshot};
use futures::future::{self, BoxFuture};
use futures::stream::StreamExt;
use ovo_ai::identity::merge_client_identity;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::{get_current_tools, get_tool_state_changes, normalize_context};
use ovo_ai::types::content::{AssistantContentBlock, StopReason, TextContent};
use ovo_ai::types::context::Context as LlmContext;
use ovo_ai::types::message::{AssistantMessage, Message, SystemMessage, ToolResultMessage};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use crate::config::{
    AgentContext, AgentLoopConfig, AgentTurnContext, AgentTurnDecision, PrepareRequestContext,
    RunFailure, StreamFn,
};
use crate::event::AgentEvent;
use crate::message::AgentMessage;
use crate::tool::ToolExecutionMode;
use crate::tool_exec::{
    ExecutedToolCall, Preparation, PreparedToolCall, create_error_tool_result,
    finalize_executed_tool_call, finalize_immediate_tool_call, prepare_tool_call,
};

/// Why an existing context cannot be continued.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ContinueError {
    /// The context contains no messages.
    #[error("Cannot continue: no messages in context")]
    NoMessages,
    /// The last message is an assistant message.
    #[error("Cannot continue from message role: assistant")]
    LastMessageIsAssistant,
}

/// An event and the signal that the consumer took it.
type EventRendezvous = (AgentEvent, oneshot::Sender<()>);

#[derive(Clone)]
pub(crate) struct Emitter {
    sender: mpsc::UnboundedSender<EventRendezvous>,
}

impl Emitter {
    pub(crate) async fn emit(&self, event: AgentEvent) {
        let (taken, wait) = oneshot::channel();
        if self.sender.unbounded_send((event, taken)).is_err() {
            return;
        }
        wait.await.unwrap_or(());
    }
}

/// The event stream of one loop run. Dropping it cancels the run token and
/// drops the loop future, the model stream, and every in-flight tool stream.
pub struct AgentEventStream {
    child: CancellationToken,
    receiver: mpsc::UnboundedReceiver<EventRendezvous>,
    driver: BoxFuture<'static, ()>,
    driver_done: bool,
}

impl fmt::Debug for AgentEventStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentEventStream")
            .finish_non_exhaustive()
    }
}

fn receive_rendezvous(
    receiver: &mut mpsc::UnboundedReceiver<EventRendezvous>,
    cx: &mut TaskContext<'_>,
) -> Poll<Option<EventRendezvous>> {
    Pin::new(receiver).poll_next(cx)
}

impl AgentEventStream {
    fn poll_rendezvous(&mut self, cx: &mut TaskContext<'_>) -> Poll<Option<EventRendezvous>> {
        if let Poll::Ready(item) = receive_rendezvous(&mut self.receiver, cx) {
            return Poll::Ready(item);
        }
        if !self.driver_done {
            if self.driver.as_mut().poll(cx) == Poll::Ready(()) {
                self.driver_done = true;
            }
            if let Poll::Ready(item) = receive_rendezvous(&mut self.receiver, cx) {
                return Poll::Ready(item);
            }
        }
        Poll::Pending
    }

    /// Receive one event together with the loop rendezvous. `Agent` uses
    /// this internally so the loop resumes only after its awaited listener
    /// has finished the event; public stream consumers keep the immediate
    /// acknowledgement below.
    pub(crate) async fn next_rendezvous(&mut self) -> Option<EventRendezvous> {
        std::future::poll_fn(|cx| self.poll_rendezvous(cx)).await
    }
}

impl Stream for AgentEventStream {
    type Item = AgentEvent;

    fn poll_next(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        this.poll_rendezvous(cx).map(|item| {
            item.map(|(event, taken)| {
                taken.send(()).unwrap_or(());
                event
            })
        })
    }
}

impl Drop for AgentEventStream {
    fn drop(&mut self) {
        self.child.cancel();
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the FnOnce loop driver is consumed when the stream future is constructed"
)]
fn stream_with_future(
    signal: CancellationToken,
    future: impl FnOnce(Emitter, CancellationToken) -> BoxFuture<'static, ()>,
) -> AgentEventStream {
    let child = signal.child_token();
    let (sender, receiver) = mpsc::unbounded();
    let emitter = Emitter { sender };
    let driver = future(emitter, child.clone());
    AgentEventStream {
        child,
        receiver,
        driver,
        driver_done: false,
    }
}

/// Start an agent loop with new prompt messages. The prompts are added to
/// the context and produce `message_start`/`message_end` events.
#[must_use]
pub fn agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    signal: CancellationToken,
    stream_fn: Arc<dyn StreamFn>,
) -> AgentEventStream {
    stream_with_future(signal, |emitter, child| {
        Box::pin(async move {
            Box::pin(run_agent_loop(
                prompts, context, config, emitter, child, stream_fn,
            ))
            .await;
        })
    })
}

/// Continue an agent loop from the current context without adding a prompt.
///
/// # Errors
/// Returns an error when the context is empty or ends with an assistant message.
pub fn agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    signal: CancellationToken,
    stream_fn: Arc<dyn StreamFn>,
) -> Result<AgentEventStream, ContinueError> {
    if context.messages.is_empty() {
        return Err(ContinueError::NoMessages);
    }
    if context
        .messages
        .last()
        .is_some_and(|message| message.role() == "assistant")
    {
        return Err(ContinueError::LastMessageIsAssistant);
    }
    Ok(stream_with_future(signal, |emitter, child| {
        Box::pin(async move {
            Box::pin(run_agent_loop_continue(
                context, config, emitter, child, stream_fn,
            ))
            .await;
        })
    }))
}

fn wall_clock_ms() -> i64 {
    let duration = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    duration.as_millis().try_into().unwrap_or(i64::MAX)
}

async fn run_agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    emitter: Emitter,
    signal: CancellationToken,
    stream_fn: Arc<dyn StreamFn>,
) {
    let initial_messages = declare_tool_changes(&context, prompts);
    let mut new_messages = Vec::with_capacity(initial_messages.len());
    let mut current_context = context.clone();

    emitter.emit(AgentEvent::AgentStart).await;
    let first_turn_span = tracing::info_span!("agent.turn");
    emitter
        .emit(AgentEvent::TurnStart)
        .instrument(first_turn_span.clone())
        .await;
    let delivery = Delivery {
        hooks: config.hooks.as_ref(),
        signal: &signal,
        emitter: &emitter,
    };
    let count = initial_messages.len();
    if let Err(failure) = delivery
        .send(
            initial_messages,
            count,
            &mut current_context,
            &mut new_messages,
        )
        .instrument(first_turn_span.clone())
        .await
    {
        emit_run_failure(failure.into(), &config.model, &signal, &emitter).await;
        return;
    }
    run_loop(
        &current_context,
        &mut new_messages,
        config,
        &signal,
        &emitter,
        stream_fn,
        first_turn_span,
    )
    .await;
}

async fn run_agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    emitter: Emitter,
    signal: CancellationToken,
    stream_fn: Arc<dyn StreamFn>,
) {
    let current_context = context;
    let mut new_messages = Vec::new();
    emitter.emit(AgentEvent::AgentStart).await;
    let first_turn_span = tracing::info_span!("agent.turn");
    emitter
        .emit(AgentEvent::TurnStart)
        .instrument(first_turn_span.clone())
        .await;
    run_loop(
        &current_context,
        &mut new_messages,
        config,
        &signal,
        &emitter,
        stream_fn,
        first_turn_span,
    )
    .await;
}

struct TurnRecord {
    message: AssistantMessage,
    tool_results: Vec<ToolResultMessage>,
    context: AgentContext,
    new_messages: Vec<AgentMessage>,
}

const fn set_thinking(config: &mut AgentLoopConfig, level: ModelThinkingLevel) {
    config.stream_options.reasoning = level.thinking();
}

fn effective_thinking(config: &AgentLoopConfig) -> ModelThinkingLevel {
    config
        .stream_options
        .reasoning
        .map_or(ModelThinkingLevel::Off, ModelThinkingLevel::from)
}

struct Delivery<'a> {
    hooks: &'a dyn crate::AgentHooks,
    signal: &'a CancellationToken,
    emitter: &'a Emitter,
}

impl Delivery<'_> {
    async fn send(
        &self,
        messages: Vec<AgentMessage>,
        claimed: usize,
        context: &mut AgentContext,
        new_messages: &mut Vec<AgentMessage>,
    ) -> Result<(), RunFailure> {
        let mut remaining = messages.into_iter();
        while let Some(message) = remaining.next() {
            let message = self.hooks.prepare_delivery(message);
            self.emitter
                .emit(AgentEvent::MessageStart {
                    message: message.clone(),
                })
                .await;
            let finalized =
                match finalize_non_system_message(&message, self.hooks, self.signal).await {
                    Ok(edited) => edited,
                    Err(failure) => {
                        // Prepared messages and injected tool declarations precede the queue batch.
                        let skip = remaining.len().saturating_sub(claimed);
                        self.hooks
                            .restore_undelivered(remaining.skip(skip).collect());
                        self.emitter.emit(AgentEvent::MessageEnd { message }).await;
                        return Err(failure);
                    }
                };
            context.messages.push(finalized.clone());
            new_messages.push(finalized.clone());
            self.emitter
                .emit(AgentEvent::MessageEnd { message: finalized })
                .await;
        }
        Ok(())
    }
}

enum LoopFailure {
    Hook(RunFailure),
    Stream(RunFailure),
}

impl From<RunFailure> for LoopFailure {
    fn from(failure: RunFailure) -> Self {
        Self::Hook(failure)
    }
}

/// Emit the failure sequence of upstream `Agent.handleRunFailure`. The
/// failure message is the only message of its synthetic turn and the only
/// message carried by `agent_end`.
async fn emit_run_failure(
    failure: LoopFailure,
    model: &Model,
    signal: &CancellationToken,
    emitter: &Emitter,
) {
    let assistant = failed_assistant_message(failure, model, None, signal);
    let message = AgentMessage::Assistant(Box::new(assistant));
    emitter
        .emit(AgentEvent::MessageStart {
            message: message.clone(),
        })
        .await;
    emitter
        .emit(AgentEvent::MessageEnd {
            message: message.clone(),
        })
        .await;
    emitter
        .emit(AgentEvent::TurnEnd {
            message: message.clone(),
            tool_results: Vec::new(),
        })
        .await;
    emitter
        .emit(AgentEvent::AgentEnd {
            messages: vec![message],
        })
        .await;
}

struct TurnEnvironment<'a> {
    signal: &'a CancellationToken,
    emitter: &'a Emitter,
    stream_fn: &'a dyn StreamFn,
}

struct TurnOutcome {
    end_run: bool,
    has_more_tool_calls: bool,
    pending_messages: Vec<AgentMessage>,
    explicit_continuation: bool,
    record: Option<TurnRecord>,
}

impl TurnOutcome {
    const fn end_run() -> Self {
        Self {
            end_run: true,
            has_more_tool_calls: false,
            pending_messages: Vec::new(),
            explicit_continuation: false,
            record: None,
        }
    }
}

#[expect(
    clippy::cognitive_complexity,
    reason = "run_turn is the turn body of upstream's single runLoop state machine"
)]
#[expect(
    clippy::too_many_lines,
    reason = "run_turn is the turn body of upstream's single runLoop state machine"
)]
async fn run_turn(
    current_context: &mut AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    config: &mut AgentLoopConfig,
    last_completed_turn: Option<&TurnRecord>,
    mut pending_messages: Vec<AgentMessage>,
    environment: &TurnEnvironment<'_>,
) -> Result<TurnOutcome, LoopFailure> {
    let mut prepared_messages = Vec::new();
    if let Some(record) = &last_completed_turn {
        if let Some(update) = config
            .hooks
            .prepare_next_turn(
                AgentTurnContext {
                    message: &record.message,
                    tool_results: &record.tool_results,
                    context: &record.context,
                    new_messages: &record.new_messages,
                },
                environment.signal,
            )
            .await
            .inspect_err(|_| {
                config
                    .hooks
                    .restore_undelivered(std::mem::take(&mut pending_messages));
            })?
        {
            if let Some(context) = update.context {
                *current_context = context;
            }
            prepared_messages = update.messages;
            if let Some(model) = update.model {
                config.model = model;
            }
            if let Some(level) = update.thinking_level {
                set_thinking(config, level);
            }
        }
        if pending_messages.is_empty() {
            pending_messages = config.hooks.get_steering_messages().await;
        }
        environment.emitter.emit(AgentEvent::TurnStart).await;
    }

    let claimed = pending_messages.len();
    prepared_messages.append(&mut pending_messages);
    let delivery = Delivery {
        hooks: config.hooks.as_ref(),
        signal: environment.signal,
        emitter: environment.emitter,
    };
    delivery
        .send(
            declare_tool_changes(current_context, prepared_messages),
            claimed,
            current_context,
            new_messages,
        )
        .await?;

    if let Some(update) = config
        .hooks
        .prepare_request(
            PrepareRequestContext {
                context: current_context,
                model: &config.model,
                thinking_level: effective_thinking(config),
            },
            environment.signal,
        )
        .await
    {
        if let Some(context) = update.context {
            *current_context = context;
        }
        if let Some(model) = update.model {
            config.model = model;
        }
        if let Some(level) = update.thinking_level {
            set_thinking(config, level);
        }
    }

    let message = stream_assistant_response(
        current_context,
        config,
        environment.signal,
        environment.emitter,
        environment.stream_fn,
    )
    .await?;
    new_messages.push(AgentMessage::Assistant(Box::new(message.clone())));

    if matches!(message.stop_reason, StopReason::Error | StopReason::Aborted) {
        let turn_context = AgentTurnContext {
            message: &message,
            tool_results: &[],
            context: current_context,
            new_messages,
        };
        let _ = config
            .hooks
            .finish_turn(turn_context, environment.signal)
            .await;
        environment
            .emitter
            .emit(AgentEvent::TurnEnd {
                message: AgentMessage::Assistant(Box::new(message)),
                tool_results: Vec::new(),
            })
            .await;
        environment
            .emitter
            .emit(AgentEvent::AgentEnd {
                messages: new_messages.clone(),
            })
            .await;
        return Ok(TurnOutcome::end_run());
    }

    let tool_calls = message
        .content
        .iter()
        .filter_map(|block| match block {
            AssistantContentBlock::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let mut tool_results = Vec::new();
    let mut has_more_tool_calls = false;
    if !tool_calls.is_empty() {
        let batch = if message.stop_reason == StopReason::Length {
            fail_tool_calls_from_truncated_message(
                &tool_calls,
                config.hooks.as_ref(),
                environment.signal,
                environment.emitter,
            )
            .await?
        } else {
            execute_tool_calls(
                current_context,
                &message,
                config,
                environment.signal,
                environment.emitter,
            )
            .await?
        };
        tool_results = batch.messages;
        has_more_tool_calls = !batch.terminate;
        for result in &tool_results {
            current_context
                .messages
                .push(AgentMessage::ToolResult(result.clone()));
            new_messages.push(AgentMessage::ToolResult(result.clone()));
        }
    }

    let record = TurnRecord {
        message: message.clone(),
        tool_results: tool_results.clone(),
        context: current_context.clone(),
        new_messages: new_messages.clone(),
    };
    let decision = config
        .hooks
        .finish_turn(
            AgentTurnContext {
                message: &record.message,
                tool_results: &record.tool_results,
                context: &record.context,
                new_messages: &record.new_messages,
            },
            environment.signal,
        )
        .await;
    environment
        .emitter
        .emit(AgentEvent::TurnEnd {
            message: AgentMessage::Assistant(Box::new(message)),
            tool_results: tool_results.clone(),
        })
        .await;
    if matches!(decision, Some(AgentTurnDecision::End)) {
        environment
            .emitter
            .emit(AgentEvent::AgentEnd {
                messages: new_messages.clone(),
            })
            .await;
        return Ok(TurnOutcome::end_run());
    }
    let mut explicit_continuation = matches!(decision, Some(AgentTurnDecision::Continue));
    pending_messages = config.hooks.get_steering_messages().await;
    if has_more_tool_calls || !pending_messages.is_empty() {
        explicit_continuation = false;
    }
    Ok(TurnOutcome {
        end_run: false,
        has_more_tool_calls,
        pending_messages,
        explicit_continuation,
        record: Some(record),
    })
}

async fn run_loop(
    initial_context: &AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    initial_config: AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
    stream_fn: Arc<dyn StreamFn>,
    first_turn_span: tracing::Span,
) {
    let mut current_context = initial_context.clone();
    // Upstream's `handleRunFailure` identifies the session model in agent
    // state, which hook-returned request routing never writes back; the
    // run-start config model is that identity as the loop can know it.
    let failure_model = initial_config.model.clone();
    let mut config = initial_config;
    let mut last_completed_turn: Option<TurnRecord> = None;
    let mut explicit_continuation = false;
    let mut pending_messages = config.hooks.get_steering_messages().await;
    let environment = TurnEnvironment {
        signal,
        emitter,
        stream_fn: stream_fn.as_ref(),
    };
    let mut first_turn_span = Some(first_turn_span);

    loop {
        let mut has_more_tool_calls = true;
        while has_more_tool_calls || !pending_messages.is_empty() {
            let turn_span = first_turn_span
                .take()
                .unwrap_or_else(|| tracing::info_span!("agent.turn"));
            let outcome = run_turn(
                &mut current_context,
                new_messages,
                &mut config,
                last_completed_turn.as_ref(),
                std::mem::take(&mut pending_messages),
                &environment,
            )
            .instrument(turn_span)
            .await;
            let outcome = match outcome {
                Ok(outcome) => outcome,
                Err(failure) => {
                    emit_run_failure(failure, &failure_model, signal, emitter).await;
                    return;
                }
            };
            if outcome.end_run {
                return;
            }
            has_more_tool_calls = outcome.has_more_tool_calls;
            pending_messages = outcome.pending_messages;
            explicit_continuation = outcome.explicit_continuation;
            last_completed_turn = outcome.record;
        }

        let follow_ups = config.hooks.get_follow_up_messages().await;
        if !follow_ups.is_empty() {
            explicit_continuation = false;
            pending_messages = follow_ups;
            continue;
        }
        if explicit_continuation {
            explicit_continuation = false;
            continue;
        }
        break;
    }
    emitter
        .emit(AgentEvent::AgentEnd {
            messages: new_messages.clone(),
        })
        .await;
}

fn llm_messages(messages: &[AgentMessage]) -> Vec<Message> {
    messages.iter().filter_map(AgentMessage::to_llm).collect()
}

fn declare_tool_changes(
    context: &AgentContext,
    pending_messages: Vec<AgentMessage>,
) -> Vec<AgentMessage> {
    let system_index = pending_messages
        .iter()
        .rposition(|message| matches!(message, AgentMessage::System(_)));
    let pending = system_index.and_then(|index| match pending_messages.get(index) {
        Some(AgentMessage::System(message)) => Some((index, message.clone())),
        _ => None,
    });
    let baseline = if let Some((index, pending_system)) = &pending {
        let mut baseline = pending_messages.clone();
        let mut stripped = pending_system.clone();
        stripped.tools_added = None;
        stripped.tools_removed = None;
        if let Some(slot) = baseline.get_mut(*index) {
            *slot = AgentMessage::System(stripped);
        }
        baseline
    } else {
        pending_messages.clone()
    };
    let mut replay = llm_messages(&context.messages);
    replay.extend(llm_messages(&baseline));
    let declared = get_current_tools(&replay);
    let executable = context
        .tools
        .iter()
        .map(|tool| tool.tool().clone())
        .collect::<Vec<_>>();
    let changes = get_tool_state_changes(&declared, &executable);
    let unchanged = changes.tools_added.is_empty() && changes.tools_removed.is_empty();

    if let Some((index, pending_system)) = pending {
        let declares_none = pending_system
            .tools_added
            .as_ref()
            .is_none_or(Vec::is_empty)
            && pending_system
                .tools_removed
                .as_ref()
                .is_none_or(Vec::is_empty);
        if unchanged && declares_none {
            return pending_messages;
        }
        let mut messages = baseline;
        let Some(message) = messages.get(index).cloned() else {
            return messages;
        };
        let AgentMessage::System(mut replacement) = message else {
            return messages;
        };
        replacement.tools_added = (!changes.tools_added.is_empty()).then_some(changes.tools_added);
        replacement.tools_removed =
            (!changes.tools_removed.is_empty()).then_some(changes.tools_removed);
        if let Some(slot) = messages.get_mut(index) {
            *slot = AgentMessage::System(replacement);
        }
        return messages;
    }
    if unchanged {
        return pending_messages;
    }
    let update = SystemMessage {
        content: ovo_ai::types::content::TextOrBlocks::Text(String::new()),
        sections: None,
        tools_added: (!changes.tools_added.is_empty()).then_some(changes.tools_added),
        tools_removed: (!changes.tools_removed.is_empty()).then_some(changes.tools_removed),
        timestamp: wall_clock_ms(),
    };
    let insertion = pending_messages
        .iter()
        .position(|message| !matches!(message, AgentMessage::System(_)))
        .unwrap_or(pending_messages.len());
    let mut messages = pending_messages;
    messages.insert(insertion, AgentMessage::System(update));
    messages
}

async fn finalize_non_system_message(
    message: &AgentMessage,
    hooks: &dyn crate::AgentHooks,
    signal: &CancellationToken,
) -> Result<AgentMessage, RunFailure> {
    if matches!(message, AgentMessage::System(_)) {
        return Ok(message.clone());
    }
    let Some(edited) = hooks.finalize_message(message, signal).await? else {
        return Ok(message.clone());
    };
    if edited.role() != message.role() {
        return Err(RunFailure("message role cannot be changed".into()));
    }
    Ok(edited)
}

async fn finalize_assistant_message(
    message: AssistantMessage,
    hooks: &dyn crate::AgentHooks,
    signal: &CancellationToken,
) -> Result<AssistantMessage, RunFailure> {
    let original = AgentMessage::Assistant(Box::new(message));
    let Some(edited) = hooks.finalize_message(&original, signal).await? else {
        return match original {
            AgentMessage::Assistant(msg) => Ok(*msg),
            _ => Err(RunFailure("message role cannot be changed".into())),
        };
    };
    if edited.role() != original.role() {
        return Err(RunFailure("message role cannot be changed".into()));
    }
    match edited {
        AgentMessage::Assistant(msg) => Ok(*msg),
        _ => Err(RunFailure("message role cannot be changed".into())),
    }
}

fn failed_assistant_message(
    failure: LoopFailure,
    model: &Model,
    thinking_level: Option<ModelThinkingLevel>,
    signal: &CancellationToken,
) -> AssistantMessage {
    let mut assistant = AssistantMessage::empty(model, wall_clock_ms());
    assistant.thinking_level = thinking_level;
    let failure = match failure {
        LoopFailure::Hook(error) => {
            assistant.error_classification =
                Some(ovo_ai::types::message::ErrorClassification::LOCAL);
            error
        }
        LoopFailure::Stream(error) => error,
    };
    assistant.content = vec![AssistantContentBlock::Text(TextContent {
        text: String::new(),
        text_signature: None,
    })];
    assistant.stop_reason = if signal.is_cancelled() {
        StopReason::Aborted
    } else {
        StopReason::Error
    };
    assistant.error_message = Some(failure.0);
    assistant
}

async fn stream_assistant_response(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
    stream_fn: &dyn StreamFn,
) -> Result<AssistantMessage, LoopFailure> {
    let span = tracing::info_span!("agent.model_call", model.id = %config.model.id);
    stream_assistant_response_inner(context, config, signal, emitter, stream_fn)
        .instrument(span)
        .await
}

async fn stream_assistant_response_inner(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
    stream_fn: &dyn StreamFn,
) -> Result<AssistantMessage, LoopFailure> {
    let transformed = config
        .hooks
        .transform_context(&context.messages, signal)
        .await?;
    let messages = transformed.unwrap_or_else(|| context.messages.clone());
    let llm_messages = config.hooks.convert_to_llm(&messages).await;
    let llm_context = normalize_context(&LlmContext {
        system_prompt: None,
        messages: llm_messages,
        tools: None,
    });

    let hooked_key = config
        .hooks
        .get_api_key(config.model.provider.as_str())
        .await;
    let mut options = config.stream_options.clone();
    if let Some(key) = hooked_key.filter(|key| !key.is_empty()) {
        options.base.api_key = Some(secrecy::SecretString::from(key));
    }
    // Upstream merges pi attribution here. ovo-ai deliberately sends no attribution by default,
    // so only the configured identity is propagated.
    options.base.identity = merge_client_identity(&[options.base.identity.as_ref()]);
    options.base.signal = Some(signal.clone());
    let mut stream = stream_fn
        .stream(&config.model, llm_context, options)
        .map_err(LoopFailure::Stream)?;

    let mut partial_seen = false;
    while let Some(event) = stream.next().await {
        if matches!(
            event,
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
        ) {
            break;
        }
        let partial = stream.partial().clone();
        match event {
            AssistantMessageEvent::Start => {
                partial_seen = true;
                context
                    .messages
                    .push(AgentMessage::Assistant(Box::new(partial.clone())));
                emitter
                    .emit(AgentEvent::MessageStart {
                        message: AgentMessage::Assistant(Box::new(partial)),
                    })
                    .await;
            }
            _ if partial_seen => {
                if let Some(last) = context.messages.last_mut() {
                    *last = AgentMessage::Assistant(Box::new(partial.clone()));
                }
                emitter
                    .emit(AgentEvent::MessageUpdate {
                        message: AgentMessage::Assistant(Box::new(partial)),
                        assistant_message_event: event,
                    })
                    .await;
            }
            _ => {}
        }
    }

    let final_message = stream.result().await;
    Ok(finalize_and_emit_assistant(
        context,
        config,
        signal,
        emitter,
        final_message,
        partial_seen,
    )
    .await)
}

async fn finalize_and_emit_assistant(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
    mut final_message: AssistantMessage,
    partial_seen: bool,
) -> AssistantMessage {
    let thinking = effective_thinking(config);
    final_message.thinking_level = Some(thinking);
    let final_message =
        match finalize_assistant_message(final_message, config.hooks.as_ref(), signal).await {
            Ok(message) => message,
            Err(failure) => {
                failed_assistant_message(failure.into(), &config.model, Some(thinking), signal)
            }
        };
    if partial_seen {
        if let Some(last) = context.messages.last_mut() {
            *last = AgentMessage::Assistant(Box::new(final_message.clone()));
        }
    } else {
        context
            .messages
            .push(AgentMessage::Assistant(Box::new(final_message.clone())));
        emitter
            .emit(AgentEvent::MessageStart {
                message: AgentMessage::Assistant(Box::new(final_message.clone())),
            })
            .await;
    }
    emitter
        .emit(AgentEvent::MessageEnd {
            message: AgentMessage::Assistant(Box::new(final_message.clone())),
        })
        .await;
    final_message
}

struct ExecutedToolBatch {
    messages: Vec<ToolResultMessage>,
    terminate: bool,
}

async fn fail_tool_calls_from_truncated_message(
    tool_calls: &[ovo_ai::types::content::ToolCall],
    hooks: &dyn crate::AgentHooks,
    signal: &CancellationToken,
    emitter: &Emitter,
) -> Result<ExecutedToolBatch, RunFailure> {
    let mut messages = Vec::new();
    for tool_call in tool_calls {
        emitter
            .emit(AgentEvent::ToolExecutionStart {
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                args: Value::Object(tool_call.arguments.clone()),
            })
            .await;
        let finalized = finalize_immediate_tool_call(
            tool_call.clone(),
            create_error_tool_result(format!(
                "Tool call \"{}\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.",
                tool_call.name
            )),
            true,
        );
        emit_tool_execution_end(&finalized, emitter).await;
        let tool_result = create_tool_result_message(&finalized);
        let tool_result = emit_tool_result_message(tool_result, hooks, signal, emitter).await?;
        messages.push(tool_result);
    }
    Ok(ExecutedToolBatch {
        messages,
        terminate: false,
    })
}

async fn execute_tool_calls(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    config: &AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
) -> Result<ExecutedToolBatch, RunFailure> {
    let tool_calls = assistant_message
        .content
        .iter()
        .filter_map(|block| match block {
            AssistantContentBlock::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let has_sequential_tool = tool_calls.iter().any(|call| {
        current_context
            .tools
            .iter()
            .find(|tool| tool.tool().name == call.name)
            .and_then(|tool| tool.execution_mode())
            == Some(ToolExecutionMode::Sequential)
    });
    if config.tool_execution == ToolExecutionMode::Sequential || has_sequential_tool {
        execute_tool_calls_sequential(
            current_context,
            assistant_message,
            &tool_calls,
            config,
            signal,
            emitter,
        )
        .await
    } else {
        execute_tool_calls_parallel(
            current_context,
            assistant_message,
            &tool_calls,
            config,
            signal,
            emitter,
        )
        .await
    }
}

async fn execute_tool_calls_sequential(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ovo_ai::types::content::ToolCall],
    config: &AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
) -> Result<ExecutedToolBatch, RunFailure> {
    let mut finalized_calls = Vec::new();
    let mut messages = Vec::new();
    for tool_call in tool_calls {
        emitter
            .emit(AgentEvent::ToolExecutionStart {
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                args: Value::Object(tool_call.arguments.clone()),
            })
            .await;
        let preparation = prepare_tool_call(
            current_context,
            assistant_message,
            tool_call,
            config.hooks.as_ref(),
            signal,
            &current_context.tools,
        )
        .await;
        let finalized = match preparation {
            Preparation::Immediate { result, is_error } => {
                finalize_immediate_tool_call(tool_call.clone(), result, is_error)
            }
            Preparation::Prepared(prepared) => {
                let executed = execute_loop_prepared_tool_call(&prepared, signal, emitter).await;
                finalize_executed_tool_call(
                    current_context,
                    assistant_message,
                    prepared,
                    executed,
                    config.hooks.as_ref(),
                    signal,
                )
                .await
            }
        };
        emit_tool_execution_end(&finalized, emitter).await;
        let result_message = create_tool_result_message(&finalized);
        let result_message =
            emit_tool_result_message(result_message, config.hooks.as_ref(), signal, emitter)
                .await?;
        finalized_calls.push(finalized);
        messages.push(result_message);
    }
    Ok(ExecutedToolBatch {
        messages,
        terminate: should_terminate(&finalized_calls),
    })
}

fn should_terminate(calls: &[crate::tool_exec::AgentToolCallOutcome]) -> bool {
    !calls.is_empty() && calls.iter().all(|call| call.result.terminate == Some(true))
}

async fn execute_tool_calls_parallel(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ovo_ai::types::content::ToolCall],
    config: &AgentLoopConfig,
    signal: &CancellationToken,
    emitter: &Emitter,
) -> Result<ExecutedToolBatch, RunFailure> {
    let mut entries = Vec::new();
    for tool_call in tool_calls {
        emitter
            .emit(AgentEvent::ToolExecutionStart {
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                args: Value::Object(tool_call.arguments.clone()),
            })
            .await;
        let preparation = prepare_tool_call(
            current_context,
            assistant_message,
            tool_call,
            config.hooks.as_ref(),
            signal,
            &current_context.tools,
        )
        .await;
        match preparation {
            Preparation::Immediate { result, is_error } => {
                let finalized = finalize_immediate_tool_call(tool_call.clone(), result, is_error);
                emit_tool_execution_end(&finalized, emitter).await;
                entries.push(ToolEntry::Done(Box::new(finalized)));
            }
            Preparation::Prepared(prepared) => {
                entries.push(ToolEntry::Prepared(Box::new(prepared)));
            }
        }
    }

    let futures = entries.into_iter().map(|entry| async {
        match entry {
            ToolEntry::Done(finalized) => *finalized,
            ToolEntry::Prepared(prepared) => {
                if signal.is_cancelled() {
                    let finalized = finalize_immediate_tool_call(
                        prepared.tool_call.clone(),
                        create_error_tool_result("Operation aborted"),
                        true,
                    );
                    emit_tool_execution_end(&finalized, emitter).await;
                    return finalized;
                }
                let executed = execute_loop_prepared_tool_call(&prepared, signal, emitter).await;
                let finalized = finalize_executed_tool_call(
                    current_context,
                    assistant_message,
                    *prepared,
                    executed,
                    config.hooks.as_ref(),
                    signal,
                )
                .await;
                emit_tool_execution_end(&finalized, emitter).await;
                finalized
            }
        }
    });
    let ordered = future::join_all(futures).await;
    // All operations have completed. Record every result before failing the turn.
    let mut messages = Vec::with_capacity(ordered.len());
    let mut first_failure = None;
    for finalized in &ordered {
        let result = create_tool_result_message(finalized);
        match emit_tool_result_message(result, config.hooks.as_ref(), signal, emitter).await {
            Ok(message) => messages.push(message),
            Err(error) => {
                first_failure.get_or_insert(error);
            }
        }
    }
    if let Some(error) = first_failure {
        return Err(error);
    }
    Ok(ExecutedToolBatch {
        messages,
        terminate: should_terminate(&ordered),
    })
}

enum ToolEntry {
    Done(Box<crate::tool_exec::AgentToolCallOutcome>),
    Prepared(Box<PreparedToolCall>),
}

async fn execute_loop_prepared_tool_call(
    prepared: &PreparedToolCall,
    signal: &CancellationToken,
    emitter: &Emitter,
) -> ExecutedToolCall {
    let span = tracing::info_span!(
        "agent.tool_call",
        tool.name = %prepared.tool_call.name,
        tool.call_id = %prepared.tool_call.id,
    );
    let mut sink = EmitterUpdateSink {
        emitter,
        tool_call: &prepared.tool_call,
    };
    crate::tool_exec::execute_prepared_tool_call(prepared, signal, &mut sink)
        .instrument(span)
        .await
}

struct EmitterUpdateSink<'a> {
    emitter: &'a Emitter,
    tool_call: &'a ovo_ai::types::content::ToolCall,
}

impl crate::tool_exec::ToolUpdateSink for EmitterUpdateSink<'_> {
    fn send_update(&mut self, update: crate::AgentToolResult) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            self.emitter
                .emit(AgentEvent::ToolExecutionUpdate {
                    tool_call_id: self.tool_call.id.clone(),
                    tool_name: self.tool_call.name.clone(),
                    args: Value::Object(self.tool_call.arguments.clone()),
                    partial_result: update,
                })
                .await;
        })
    }
}

async fn emit_tool_execution_end(
    finalized: &crate::tool_exec::AgentToolCallOutcome,
    emitter: &Emitter,
) {
    emitter
        .emit(AgentEvent::ToolExecutionEnd {
            tool_call_id: finalized.tool_call.id.clone(),
            tool_name: finalized.tool_call.name.clone(),
            result: finalized.result.clone(),
            is_error: finalized.is_error,
            duration_ms: finalized.duration_ms,
        })
        .await;
}

fn create_tool_result_message(
    finalized: &crate::tool_exec::AgentToolCallOutcome,
) -> ToolResultMessage {
    ToolResultMessage {
        tool_call_id: finalized.tool_call.id.clone(),
        tool_name: finalized.tool_call.name.clone(),
        content: finalized.result.content.clone(),
        details: finalized.result.details.clone(),
        usage: finalized.result.usage,
        is_error: finalized.is_error,
        nested_calls: None,
        duration_ms: finalized.duration_ms,
        timestamp: wall_clock_ms(),
    }
}

async fn emit_tool_result_message(
    message: ToolResultMessage,
    hooks: &dyn crate::AgentHooks,
    signal: &CancellationToken,
    emitter: &Emitter,
) -> Result<ToolResultMessage, RunFailure> {
    let original = AgentMessage::ToolResult(message.clone());
    emitter
        .emit(AgentEvent::MessageStart {
            message: original.clone(),
        })
        .await;
    let finalized = match finalize_non_system_message(&original, hooks, signal).await {
        Ok(AgentMessage::ToolResult(edited)) => edited,
        Ok(_) => {
            emitter
                .emit(AgentEvent::MessageEnd { message: original })
                .await;
            return Err(RunFailure("message role cannot be changed".into()));
        }
        Err(failure) => {
            emitter
                .emit(AgentEvent::MessageEnd { message: original })
                .await;
            return Err(failure);
        }
    };
    emitter
        .emit(AgentEvent::MessageEnd {
            message: AgentMessage::ToolResult(finalized.clone()),
        })
        .await;
    Ok(finalized)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use futures::StreamExt;

    use super::*;

    fn rendezvous_probe(emitter: Emitter, continued: Arc<AtomicBool>) -> BoxFuture<'static, ()> {
        Box::pin(async move {
            emitter.emit(AgentEvent::AgentStart).await;
            continued.store(true, Ordering::Release);
            emitter.emit(AgentEvent::TurnStart).await;
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn emit_waits_until_the_event_is_taken() {
        let continued = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&continued);
        let mut stream = stream_with_future(CancellationToken::new(), move |emitter, _| {
            rendezvous_probe(emitter, flag)
        });

        let first = stream.next().await.expect("first event");
        assert!(matches!(first, AgentEvent::AgentStart));
        assert!(!continued.load(Ordering::Acquire));

        let second = stream.next().await.expect("second event");
        assert!(matches!(second, AgentEvent::TurnStart));
        assert!(continued.load(Ordering::Acquire));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn concurrent_emitters_both_make_rendezvous_progress() {
        let (sender, mut receiver) = mpsc::unbounded();
        let first = Emitter {
            sender: sender.clone(),
        };
        let second = Emitter { sender };
        let mut first_task = tokio::spawn(async move { first.emit(AgentEvent::AgentStart).await });
        let mut second_task = tokio::spawn(async move { second.emit(AgentEvent::TurnStart).await });
        tokio::task::yield_now().await;
        assert!(!first_task.is_finished() && !second_task.is_finished());

        let (first_event, first_taken) = receiver.next().await.expect("first emitted event");
        first_taken.send(()).unwrap_or(());
        assert!(matches!(
            first_event,
            AgentEvent::AgentStart | AgentEvent::TurnStart
        ));
        tokio::task::yield_now().await;
        let (second_event, second_taken) = receiver.next().await.expect("second emitted event");
        second_taken.send(()).unwrap_or(());
        assert!(matches!(
            second_event,
            AgentEvent::AgentStart | AgentEvent::TurnStart
        ));
        assert_ne!(
            std::mem::discriminant(&first_event),
            std::mem::discriminant(&second_event)
        );
        (&mut first_task).await.expect("first emitter");
        (&mut second_task).await.expect("second emitter");
    }
}
