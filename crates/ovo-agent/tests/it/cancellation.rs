//! Structured-cancellation tests for the low-level loop.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use futures::future::BoxFuture;
use futures::stream::{self, StreamExt};
use futures::task::noop_waker_ref;
use ovo_agent::{
    Agent, AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentOptions, AgentTool,
    ToolCallRequest, ToolRun, ToolRunEvent, agent_loop,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::stream::{AssistantStream, DoneReason};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::ToolCall;
use ovo_ai::types::message::{AssistantMessage, UserMessage};
use ovo_ai::types::model::Model;
use ovo_ai::types::tool::Tool;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::support::zero_usage;

fn model() -> Model {
    serde_json::from_value(json!({
        "id":"faux-1","name":"Faux","api":"faux","provider":"faux","baseUrl":"faux:",
        "input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},
        "reasoning":false,"contextWindow":128000,"maxTokens":16384
    }))
    .expect("model")
}

fn base_message(model: &Model) -> AssistantMessage {
    serde_json::from_value(json!({
        "role":"assistant","content":[],"api":model.api.as_str(),"provider":model.provider.as_str(),"model":model.id,
        "usage":serde_json::to_value(zero_usage()).expect("usage"),"stopReason":"pending","timestamp":0
    }))
    .expect("assistant base")
}

fn user() -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: ovo_ai::types::content::TextOrBlocksWithImages::Text("hi".to_owned()),
        timestamp: 1,
    })
}

fn config(tools: Vec<Arc<dyn AgentTool>>) -> (AgentContext, AgentLoopConfig) {
    let config = AgentLoopConfig::new(model());
    (AgentContext::new(Vec::new(), tools), config)
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_stream_during_model_streaming_cancels_provider_signal() {
    let seen = Arc::new(Mutex::new(None));
    let seen_stream = Arc::clone(&seen);
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, options: SimpleStreamOptions| {
            let signal = options.base.signal.clone().expect("signal");
            *seen_stream.lock().expect("seen") = Some(signal.clone());
            let (mut sender, stream) = AssistantStream::channel(base_message(model), 4);
            tokio::spawn(async move {
                let _ = sender.start().await;
                signal.cancelled().await;
            });
            Ok(stream)
        },
    );
    let (context, loop_config) = config(Vec::new());
    let token = CancellationToken::new();
    let mut events = agent_loop(vec![user()], context, loop_config, token, stream_fn);
    loop {
        match events.next().await {
            Some(AgentEvent::MessageStart { message }) if message.role() == "assistant" => break,
            Some(_) => {}
            None => panic!("stream ended before assistant response"),
        }
    }
    drop(events);
    let signal = seen
        .lock()
        .expect("seen")
        .as_ref()
        .expect("provider signal")
        .clone();
    for _ in 0..20 {
        if signal.is_cancelled() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(signal.is_cancelled());
}

struct GuardedTool {
    declaration: Tool,
    live: Arc<AtomicUsize>,
    signal: Arc<Mutex<Option<CancellationToken>>>,
    respect_signal: bool,
}

struct LiveGuard(Arc<AtomicUsize>);
impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl AgentTool for GuardedTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }
    fn label(&self) -> &str {
        "guarded"
    }
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        *self.signal.lock().expect("tool signal") = Some(call.signal.clone());
        self.live.fetch_add(1, Ordering::SeqCst);
        let guard = LiveGuard(Arc::clone(&self.live));
        let respect_signal = self.respect_signal;
        stream::once(async move {
            let _guard = guard;
            if respect_signal {
                call.signal.cancelled().await;
            } else {
                futures::future::pending::<()>().await;
            }
            ToolRunEvent::Finished(Err(ovo_agent::ToolError::new("Operation aborted")))
        })
        .boxed()
    }
}

fn tool_call() -> ToolCall {
    serde_json::from_value(json!({"type":"toolCall","id":"call-1","name":"guarded","arguments":{}}))
        .expect("tool call")
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the StreamFn closure shape requires the Result"
)]
fn tool_stream(model: &Model) -> Result<AssistantStream, ovo_agent::RunFailure> {
    let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
    tokio::spawn(async move {
        let _ = sender.start().await;
        if let Ok(index) = sender.toolcall_start(tool_call()).await {
            let _ = sender.toolcall_end(index).await;
        }
        let _ = sender.done(DoneReason::ToolUse).await;
    });
    Ok(stream)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the StreamFn closure shape requires the Result"
)]
fn text_stream(model: &Model) -> Result<AssistantStream, ovo_agent::RunFailure> {
    let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
    tokio::spawn(async move {
        let _ = sender.start().await;
        if let Ok(index) = sender.text_start().await {
            let _ = sender.text_delta(index, "done").await;
            let _ = sender
                .text_end(
                    index,
                    ovo_ai::types::content::TextContent {
                        text: "done".to_owned(),
                        text_signature: None,
                    },
                )
                .await;
        }
        let _ = sender.done(DoneReason::Stop).await;
    });
    Ok(stream)
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_stream_inside_tool_cancels_and_drops_tool() {
    let live = Arc::new(AtomicUsize::new(0));
    let tool_signal = Arc::new(Mutex::new(None));
    let tool = Arc::new(GuardedTool {
        declaration: Tool {
            name: "guarded".to_owned(),
            description: "guarded".to_owned(),
            parameters: serde_json::from_value(json!({"type":"object"})).expect("schema"),
            constrained_sampling: None,
        },
        live: Arc::clone(&live),
        signal: Arc::clone(&tool_signal),
        respect_signal: false,
    });
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            tool_stream(model)
        },
    );
    let (context, loop_config) = config(vec![tool]);
    let token = CancellationToken::new();
    let mut events = agent_loop(vec![user()], context, loop_config, token, stream_fn);
    loop {
        if matches!(
            events.next().await,
            Some(AgentEvent::ToolExecutionStart { .. })
        ) {
            break;
        }
    }
    // The loop is rendezvous-driven: polling the next event is what advances
    // preparation/execution after the start event is taken.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(10), events.next()).await;
    for _ in 0..20 {
        if live.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(live.load(Ordering::SeqCst), 1);
    drop(events);
    for _ in 0..20 {
        if live.load(Ordering::SeqCst) == 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(live.load(Ordering::SeqCst), 0);
    assert!(
        tool_signal
            .lock()
            .expect("tool signal")
            .as_ref()
            .expect("tool signal")
            .is_cancelled()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cancelling_token_inside_tool_cancels_tool_and_terminates_run() {
    let live = Arc::new(AtomicUsize::new(0));
    let tool_signal = Arc::new(Mutex::new(None));
    let tool = Arc::new(GuardedTool {
        declaration: Tool {
            name: "guarded".to_owned(),
            description: "guarded".to_owned(),
            parameters: serde_json::from_value(json!({"type":"object"})).expect("schema"),
            constrained_sampling: None,
        },
        live,
        signal: Arc::clone(&tool_signal),
        respect_signal: true,
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                tool_stream(model)
            } else {
                text_stream(model)
            }
        },
    );
    let (context, loop_config) = config(vec![tool]);
    let token = CancellationToken::new();
    let mut events = agent_loop(vec![user()], context, loop_config, token.clone(), stream_fn);
    loop {
        if matches!(
            events.next().await,
            Some(AgentEvent::ToolExecutionStart { .. })
        ) {
            break;
        }
    }
    // The loop is rendezvous-driven: polling the next event is what advances
    // preparation/execution after the start event is taken.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(10), events.next()).await;
    token.cancel();
    let mut saw_end = false;
    loop {
        let next = tokio::time::timeout(std::time::Duration::from_secs(1), events.next()).await;
        match next {
            Ok(Some(event)) => {
                if matches!(event, AgentEvent::AgentEnd { .. }) {
                    saw_end = true;
                }
            }
            Ok(None) => break,
            Err(_) => panic!(
                "run stalled after cancellation; tool token {:?} cancelled {:?}",
                tool_signal
                    .lock()
                    .expect("tool signal")
                    .as_ref()
                    .map(CancellationToken::is_cancelled),
                token.is_cancelled()
            ),
        }
    }
    assert!(saw_end);
    assert!(
        tool_signal
            .lock()
            .expect("tool signal")
            .as_ref()
            .expect("tool signal")
            .is_cancelled()
    );
}

#[derive(Clone, Copy)]
enum BlockingStage {
    TransformContext,
    PrepareRequest,
    BeforeToolCall,
    PrepareNextTurn,
}

struct BlockingHook {
    stage: BlockingStage,
    entered: Arc<tokio::sync::Notify>,
    seen_signal: Arc<Mutex<Option<CancellationToken>>>,
    finish_calls: Arc<AtomicUsize>,
}

impl ovo_agent::AgentHooks for BlockingHook {
    fn transform_context<'a>(
        &'a self,
        _messages: &'a [AgentMessage],
        signal: &'a CancellationToken,
    ) -> futures::future::BoxFuture<'a, Result<Option<Vec<AgentMessage>>, ovo_agent::RunFailure>>
    {
        Box::pin(async move {
            if matches!(self.stage, BlockingStage::TransformContext) {
                self.entered.notify_one();
                *self.seen_signal.lock().expect("hook signal") = Some(signal.clone());
                signal.cancelled().await;
            }
            Ok(None)
        })
    }

    fn before_tool_call<'a>(
        &'a self,
        _ctx: ovo_agent::BeforeToolCallContext<'a>,
        signal: &'a CancellationToken,
    ) -> futures::future::BoxFuture<'a, Option<ovo_agent::BeforeToolCallResult>> {
        Box::pin(async move {
            if matches!(self.stage, BlockingStage::BeforeToolCall) {
                self.entered.notify_one();
                *self.seen_signal.lock().expect("hook signal") = Some(signal.clone());
                signal.cancelled().await;
            }
            None
        })
    }

    fn prepare_request<'a>(
        &'a self,
        _request: ovo_agent::PrepareRequestContext<'a>,
        signal: &'a CancellationToken,
    ) -> futures::future::BoxFuture<'a, Option<ovo_agent::AgentRequestUpdate>> {
        Box::pin(async move {
            if matches!(self.stage, BlockingStage::PrepareRequest) {
                self.entered.notify_one();
                *self.seen_signal.lock().expect("hook signal") = Some(signal.clone());
                signal.cancelled().await;
            }
            None
        })
    }

    fn finish_turn<'a>(
        &'a self,
        _turn: ovo_agent::AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> futures::future::BoxFuture<'a, Option<ovo_agent::AgentTurnDecision>> {
        Box::pin(async move {
            if matches!(self.stage, BlockingStage::PrepareNextTurn)
                && self.finish_calls.fetch_add(1, Ordering::SeqCst) == 0
            {
                return Some(ovo_agent::AgentTurnDecision::Continue);
            }
            None
        })
    }

    fn prepare_next_turn<'a>(
        &'a self,
        _turn: ovo_agent::AgentTurnContext<'a>,
        signal: &'a CancellationToken,
    ) -> futures::future::BoxFuture<
        'a,
        Result<Option<ovo_agent::AgentLoopTurnUpdate>, ovo_agent::RunFailure>,
    > {
        Box::pin(async move {
            if matches!(self.stage, BlockingStage::PrepareNextTurn) {
                self.entered.notify_one();
                *self.seen_signal.lock().expect("hook signal") = Some(signal.clone());
                signal.cancelled().await;
            }
            Ok(None)
        })
    }
}

async fn cancellation_in_hook_terminates(stage: BlockingStage) {
    let entered = Arc::new(tokio::sync::Notify::new());
    let before_tool = matches!(stage, BlockingStage::BeforeToolCall);
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if before_tool && calls.fetch_add(1, Ordering::SeqCst) == 0 {
                tool_stream(model)
            } else {
                text_stream(model)
            }
        },
    );
    let tools = if before_tool {
        vec![Arc::new(GuardedTool {
            declaration: Tool {
                name: "guarded".to_owned(),
                description: "guarded".to_owned(),
                parameters: serde_json::from_value(json!({"type":"object"})).expect("schema"),
                constrained_sampling: None,
            },
            live: Arc::new(AtomicUsize::new(0)),
            signal: Arc::new(Mutex::new(None)),
            respect_signal: true,
        }) as Arc<dyn AgentTool>]
    } else {
        Vec::new()
    };
    let (context, mut loop_config) = config(tools);
    loop_config.hooks = Arc::new(BlockingHook {
        stage,
        entered: Arc::clone(&entered),
        seen_signal: Arc::new(Mutex::new(None)),
        finish_calls: Arc::new(AtomicUsize::new(0)),
    });
    let token = CancellationToken::new();
    let mut events = agent_loop(vec![user()], context, loop_config, token.clone(), stream_fn);
    let producer = tokio::spawn(async move { while events.next().await.is_some() {} });
    entered.notified().await;
    token.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(1), producer)
        .await
        .expect("loop stalled after cancellation inside hook")
        .expect("producer");
}

#[tokio::test(flavor = "current_thread")]
async fn cancelling_token_inside_transform_context_terminates_run() {
    cancellation_in_hook_terminates(BlockingStage::TransformContext).await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelling_token_inside_prepare_request_terminates_run() {
    cancellation_in_hook_terminates(BlockingStage::PrepareRequest).await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelling_token_inside_before_tool_hook_terminates_run() {
    cancellation_in_hook_terminates(BlockingStage::BeforeToolCall).await;
}

struct CaptureSpawn {
    captured: Arc<Mutex<Vec<BoxFuture<'static, ()>>>>,
}

impl ovo_agent::Spawn for CaptureSpawn {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        self.captured.lock().expect("captured").push(task);
    }
}

struct GatedBlockListener {
    gate: Arc<AtomicBool>,
    entered: Arc<AtomicUsize>,
}

impl ovo_agent::AgentListener for GatedBlockListener {
    fn on_event<'a>(&'a self, _event: &'a AgentEvent) -> BoxFuture<'a, ()> {
        let gate = Arc::clone(&self.gate);
        let entered = Arc::clone(&self.entered);
        Box::pin(async move {
            if gate.load(Ordering::SeqCst) {
                entered.fetch_add(1, Ordering::SeqCst);
                futures::future::pending::<()>().await;
            }
        })
    }
}

/// A driver task dropped before its first poll never runs, so the run must be
/// released by dropping the task itself; one blocked inside the first listener
/// is released the same way. Either way the completion waiters wake, the
/// provider is never called, streaming state clears, and the agent accepts a
/// subsequent prompt.
async fn discarded_driver_case(poll_to_listener: bool, abort_first: bool) {
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_calls = Arc::clone(&calls);
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            stream_calls.fetch_add(1, Ordering::SeqCst);
            text_stream(model)
        },
    );
    let captured = Arc::new(Mutex::new(Vec::new()));
    let spawn = Arc::new(CaptureSpawn {
        captured: Arc::clone(&captured),
    });
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    let gate = Arc::new(AtomicBool::new(true));
    let entered = Arc::new(AtomicUsize::new(0));
    options.listener = Some(Arc::new(GatedBlockListener {
        gate: Arc::clone(&gate),
        entered: Arc::clone(&entered),
    }));
    let agent = Agent::new(options, spawn);
    let mut handle = agent.prompt(vec![user()]).expect("prompt");
    let mut idle = agent.wait_for_idle();
    let wakes: [Arc<crate::support::CountWake>; 2] = Default::default();
    for (waiter, wake) in [&mut handle, &mut idle].into_iter().zip(&wakes) {
        let waker = std::task::Waker::from(Arc::clone(wake));
        assert!(
            std::pin::Pin::new(waiter)
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
    }

    let mut task = captured
        .lock()
        .expect("captured")
        .pop()
        .expect("driver task");
    if poll_to_listener {
        let waker = noop_waker_ref();
        let mut cx = Context::from_waker(waker);
        assert!(matches!(task.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(
            entered.load(Ordering::SeqCst),
            1,
            "the first manual poll must reach the blocking listener"
        );
    }
    if abort_first {
        agent.abort();
    }
    drop(task);
    gate.store(false, Ordering::SeqCst);

    for wake in wakes {
        assert!(wake.0.load(Ordering::SeqCst) > 0, "waiter was not woken");
    }
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        futures::future::join(handle, idle),
    )
    .await
    .expect("discarding the driver must resolve both run and idle waiters");
    assert!(!agent.state().is_streaming);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "a discarded driver must never reach the provider"
    );
    assert!(agent.state().streaming_message.is_none());
    assert!(agent.state().pending_tool_calls.is_empty());

    let follow = agent
        .prompt(vec![user()])
        .expect("the next prompt must be accepted");
    let next = captured
        .lock()
        .expect("captured")
        .pop()
        .expect("next driver task");
    tokio::spawn(next);
    tokio::time::timeout(std::time::Duration::from_secs(1), follow)
        .await
        .expect("the next run must complete once its driver is spawned");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!agent.state().is_streaming);
}

#[tokio::test(flavor = "current_thread")]
async fn discarded_unpolled_driver_releases_run() {
    for poll_to_listener in [false, true] {
        for abort_first in [false, true] {
            discarded_driver_case(poll_to_listener, abort_first).await;
        }
    }
}

async fn dropping_stream_inside_hook_cancels_hook_signal(stage: BlockingStage) {
    let entered = Arc::new(tokio::sync::Notify::new());
    let seen_signal = Arc::new(Mutex::new(None));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model)
        },
    );
    let (context, mut loop_config) = config(Vec::new());
    loop_config.hooks = Arc::new(BlockingHook {
        stage,
        entered: Arc::clone(&entered),
        seen_signal: Arc::clone(&seen_signal),
        finish_calls: Arc::new(AtomicUsize::new(0)),
    });
    let token = CancellationToken::new();
    let mut events = agent_loop(vec![user()], context, loop_config, token, stream_fn);
    let mut hook_entered = false;
    for _ in 0..32 {
        tokio::select! {
            event = events.next() => {
                if event.is_none() {
                    break;
                }
            }
            () = entered.notified() => {
                hook_entered = true;
                break;
            }
        }
    }
    assert!(hook_entered);
    drop(events);
    for _ in 0..20 {
        if seen_signal
            .lock()
            .expect("hook signal")
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("hook signal was not cancelled after dropping the event stream");
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_stream_inside_prepare_request_hook_cancels_hook_signal() {
    dropping_stream_inside_hook_cancels_hook_signal(BlockingStage::PrepareRequest).await;
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_stream_between_turns_cancels_hook_signal() {
    dropping_stream_inside_hook_cancels_hook_signal(BlockingStage::PrepareNextTurn).await;
}
