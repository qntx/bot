// Ported from earendil-works/pi packages/agent/test/agent.test.ts (MIT).
//! Behaviour tests for the stateful `Agent` runtime.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::future::FutureExt;
use futures::stream::{self, StreamExt};
use ovo_agent::{
    Agent, AgentHooks, AgentInitialState, AgentMessage, AgentOptions, AgentTool, AgentToolResult,
    BeforeToolCallContext, BeforeToolCallResult, QueueMode, RunToolCallOptions, ToolCallRequest,
    ToolRun, ToolRunEvent, run_tool_call,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::stream::{AssistantStream, DoneReason};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::{ToolCall, UserContentBlock};
use ovo_ai::types::message::{AssistantMessage, UserMessage};
use ovo_ai::types::model::Model;
use ovo_ai::types::tool::Tool;
use serde_json::json;
use tokio::sync::Notify;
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

#[expect(
    clippy::unnecessary_wraps,
    reason = "the StreamFn closure shape requires the Result"
)]
fn text_stream(
    model: &Model,
    text: &'static str,
) -> Result<AssistantStream, ovo_agent::RunFailure> {
    let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
    tokio::spawn(async move {
        let _ = sender.start().await;
        if let Ok(index) = sender.text_start().await {
            let _ = sender.text_delta(index, text).await;
            let _ = sender
                .text_end(
                    index,
                    ovo_ai::types::content::TextContent {
                        text: text.to_owned(),
                        text_signature: None,
                    },
                )
                .await;
        }
        let _ = sender.done(DoneReason::Stop).await;
    });
    Ok(stream)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the StreamFn closure shape requires the Result"
)]
fn tool_call_stream(
    model: &Model,
    call: ToolCall,
) -> Result<AssistantStream, ovo_agent::RunFailure> {
    let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
    tokio::spawn(async move {
        let _ = sender.start().await;
        if let Ok(index) = sender.toolcall_start(call).await {
            let _ = sender.toolcall_end(index).await;
        }
        let _ = sender.done(DoneReason::ToolUse).await;
    });
    Ok(stream)
}

fn text_tool(_id: &str, name: &str) -> Tool {
    Tool {
        name: name.to_owned(),
        description: "test tool".to_owned(),
        parameters: serde_json::from_value(json!({"type":"object"})).expect("schema"),
        constrained_sampling: None,
    }
}

fn tool_call(id: &str, name: &str) -> ToolCall {
    serde_json::from_value(json!({
        "type":"toolCall","id":id,"name":name,"arguments":{}
    }))
    .expect("tool call")
}

struct FnTool {
    declaration: Tool,
    run: Arc<dyn Fn(ToolCallRequest) -> ToolRun + Send + Sync>,
}

impl AgentTool for FnTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }
    fn label(&self) -> &str {
        "test tool"
    }
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        (self.run)(call)
    }
}

fn user_text(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: ovo_ai::types::content::TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 1,
    })
}

fn agent_with_stream(
    stream_fn: Arc<dyn ovo_agent::StreamFn>,
    tools: Vec<Arc<dyn AgentTool>>,
) -> Agent {
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state = AgentInitialState::new();
    options.initial_state.model = Some(model());
    options.initial_state.tools = tools;
    Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn state_mutators_queues_and_idle_handle() {
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model, "done")
        },
    );
    let agent = agent_with_stream(stream_fn, Vec::new());
    agent.set_thinking_level(ovo_ai::types::model::ModelThinkingLevel::High);
    agent.set_session_id(Some("session-a".to_owned()));
    agent.steer(user_text("steer"));
    agent.steer(user_text("next"));
    agent.follow_up(user_text("follow"));
    assert_eq!(agent.steering_mode(), QueueMode::OneAtATime);
    assert_eq!(agent.pending_queue_counts(), (2, 1));
    agent.set_steering_mode(QueueMode::All);
    assert_eq!(agent.pending_queue_counts(), (2, 1));
    assert!(
        !ovo_ai::json::to_string(&agent.state().messages)
            .expect("messages")
            .contains("steer")
    );
    agent.clear_steering_queue();
    assert_eq!(agent.pending_queue_counts(), (0, 1));
    agent.abort();
    agent.wait_for_idle().await;
    assert!(!agent.state().is_streaming);
}

#[tokio::test(flavor = "current_thread")]
async fn prompt_text_shape_and_options_reach_stream_fn() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen);
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, options: SimpleStreamOptions| {
            seen_clone.lock().expect("seen").push(json!({
                "sessionId": options.base.session_id,
                "hasProviderEvents": options.base.on_provider_stream_event.is_some(),
                "identity": options.base.identity,
            }));
            text_stream(model, "done")
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    options.stream_options.base.session_id = Some("session-1".to_owned());
    options.stream_options.base.on_provider_stream_event =
        Some(Arc::new(|_, _| Box::pin(async {})));
    let spawn = Arc::new(|task: BoxFuture<'static, ()>| {
        tokio::spawn(task);
    });
    let agent = Agent::new(options, spawn);
    let image = serde_json::from_value(json!({"type":"image","data":"","mimeType":"image/png"}))
        .expect("image");
    let handle = agent.prompt_text("hello", vec![image]).expect("prompt");
    handle.await;
    let messages = agent.state().messages;
    let user = messages
        .iter()
        .find_map(|message| match message {
            AgentMessage::User(user) => Some(user),
            _ => None,
        })
        .expect("user message");
    let ovo_ai::types::content::TextOrBlocksWithImages::Blocks(blocks) = &user.content else {
        panic!("prompt_text must use block content")
    };
    assert!(matches!(&blocks[0], UserContentBlock::Text(text) if text.text == "hello"));
    assert!(matches!(&blocks[1], UserContentBlock::Image(_)));
    let seen = seen.lock().expect("seen");
    assert_eq!(seen[0]["sessionId"], json!("session-1"));
    assert_eq!(seen[0]["hasProviderEvents"], json!(true));
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_rejected_assistant_keeps_billed_usage() {
    struct RejectAssistant;
    impl AgentHooks for RejectAssistant {
        fn finalize_message<'a>(
            &'a self,
            message: &'a AgentMessage,
            _: &'a CancellationToken,
        ) -> BoxFuture<'a, Result<Option<AgentMessage>, ovo_agent::RunFailure>> {
            Box::pin(async move {
                if matches!(message, AgentMessage::Assistant(_)) {
                    return Err(ovo_agent::RunFailure("rejected".into()));
                }
                Ok(None)
            })
        }
    }
    let mut usage = zero_usage();
    usage.output = 2;
    usage.total_tokens = 2;
    usage.cost.total = 0.125;
    usage.cost.total_from_provider = Some(true);
    let mut options = AgentOptions::new(Arc::new(
        move |model: &Model, _: TranscriptContext, _: SimpleStreamOptions| {
            let mut response = base_message(model);
            response.usage = usage;
            let (mut sender, stream) = AssistantStream::channel(response, 16);
            tokio::spawn(async move {
                sender.start().await.expect("start");
                sender.done(DoneReason::Stop).await.expect("done");
            });
            Ok(stream)
        },
    ));
    options.initial_state.model = Some(model());
    options.hooks = Arc::new(RejectAssistant);
    let agent = Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    );
    agent.prompt_text("hello", vec![]).expect("prompt").await;
    let state = agent.state();
    let Some(AgentMessage::Assistant(assistant)) = state.messages.last() else {
        panic!("terminal message")
    };
    assert_eq!(assistant.error_message.as_deref(), Some("rejected"));
    assert_eq!(
        assistant.usage, usage,
        "provider-billed usage must survive rejection"
    );
}

struct RejectFirst;

impl AgentHooks for RejectFirst {
    fn finalize_message<'a>(
        &'a self,
        message: &'a AgentMessage,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<AgentMessage>, ovo_agent::RunFailure>> {
        Box::pin(async move {
            if *message == user_text("A") {
                return Err(ovo_agent::RunFailure("reject".into()));
            }
            Ok(None)
        })
    }
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_queue_suffix_on_continue() {
    for follow in [false, true] {
        let mut options = AgentOptions::new(Arc::new(
            |model: &Model, _: TranscriptContext, _: SimpleStreamOptions| {
                text_stream(model, "done")
            },
        ));
        options.initial_state.model = Some(model());
        options.hooks = Arc::new(RejectFirst);
        options.steering_mode = QueueMode::All;
        options.follow_up_mode = QueueMode::All;
        let agent = Agent::new(
            options,
            Arc::new(|task| {
                tokio::spawn(task);
            }),
        );
        agent.replace_messages(vec![AgentMessage::Assistant(Box::new(base_message(
            &model(),
        )))]);
        for text in ["A", "B", "C"] {
            if follow {
                agent.follow_up(user_text(text));
            } else {
                agent.steer(user_text(text));
            }
        }
        let run = agent.continue_run().expect("continuation");
        if follow {
            agent.follow_up(user_text("D"));
        } else {
            agent.steer(user_text("D"));
        }
        run.await;
        let (steer, follow_up) = agent.clear_all_queues();
        assert_eq!(
            if follow { follow_up } else { steer },
            [user_text("B"), user_text("C"), user_text("D")],
            "restore before newer messages"
        );
    }
}

struct RoutingHooks {
    routed: Model,
}

impl AgentHooks for RoutingHooks {
    fn prepare_request<'a>(
        &'a self,
        _request: ovo_agent::PrepareRequestContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::AgentRequestUpdate>> {
        let mut update = ovo_agent::AgentRequestUpdate::new();
        update.model = Some(self.routed.clone());
        Box::pin(async move { Some(update) })
    }
}

/// Upstream `handleRunFailure` identifies the session model in agent state,
/// which `prepareRequest` request routing never writes back: a routed
/// request whose stream factory then fails must still report the session
/// model, not the routed one.
#[tokio::test(flavor = "current_thread")]
async fn run_failure_identifies_the_session_model_not_the_routed_model() {
    let mut routed = model();
    routed.id = "routed-b".to_owned();
    routed.provider = ovo_ai::types::api::ProviderId::from("routed");
    let stream_fn = Arc::new(
        move |_model: &Model,
              _context: TranscriptContext,
              _options: SimpleStreamOptions|
              -> Result<AssistantStream, ovo_agent::RunFailure> {
            Err(ovo_agent::RunFailure("settings invalid".to_owned()))
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state = AgentInitialState::new();
    options.initial_state.model = Some(model());
    options.hooks = Arc::new(RoutingHooks { routed });
    let agent = Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    );
    let mut subscription = agent.subscribe(32);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    handle.await;

    let mut sequence = Vec::new();
    let mut failure_message = None;
    while let Some(Some(event)) = subscription.next().now_or_never() {
        let event = event.expect("no lag with capacity 32");
        match &event {
            ovo_agent::AgentEvent::MessageStart { .. } => sequence.push("message_start"),
            ovo_agent::AgentEvent::MessageEnd { message } => {
                sequence.push("message_end");
                if let AgentMessage::Assistant(assistant) = message
                    && assistant.error_message.is_some()
                {
                    failure_message = Some((**assistant).clone());
                }
            }
            ovo_agent::AgentEvent::TurnEnd { .. } => sequence.push("turn_end"),
            ovo_agent::AgentEvent::AgentEnd { .. } => sequence.push("agent_end"),
            _ => {}
        }
    }
    assert_eq!(
        sequence[..sequence.len() - 4],
        ["message_start", "message_end"],
        "the user message has the only other events"
    );
    assert_eq!(
        sequence[sequence.len() - 4..],
        ["message_start", "message_end", "turn_end", "agent_end"]
    );
    let failure = failure_message.expect("failure message");
    assert_eq!(failure.model, "faux-1");
    assert_eq!(failure.provider.as_str(), "faux");
    assert_eq!(failure.error_message.as_deref(), Some("settings invalid"));
    assert_eq!(
        failure.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
}

struct SignalHooks {
    seen: Arc<Mutex<Option<CancellationToken>>>,
}
impl AgentHooks for SignalHooks {
    fn transform_context<'a>(
        &'a self,
        _messages: &'a [AgentMessage],
        signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Option<Vec<AgentMessage>>, ovo_agent::RunFailure>> {
        *self.seen.lock().expect("signal") = Some(signal.clone());
        Box::pin(async { Ok(None) })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn hooks_receive_the_run_signal() {
    let seen = Arc::new(Mutex::new(None));
    let hooks = Arc::new(SignalHooks {
        seen: Arc::clone(&seen),
    });
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, options: SimpleStreamOptions| {
            let (mut sender, stream) = AssistantStream::channel(base_message(model), 4);
            let signal = options.base.signal.clone().expect("run signal");
            tokio::spawn(async move {
                let _ = sender.start().await;
                signal.cancelled().await;
                let _ = sender
                    .error(
                        ovo_ai::stream::ErrorReason::Aborted,
                        "Operation aborted".to_owned(),
                    )
                    .await;
            });
            Ok(stream)
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    options.hooks = hooks;
    let agent = Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    );
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    for _ in 0..100 {
        if seen.lock().expect("signal").is_some() {
            break;
        }
        tokio::task::yield_now().await;
    }
    agent.abort();
    handle.await;
    assert!(
        seen.lock()
            .expect("signal")
            .as_ref()
            .expect("hook signal")
            .is_cancelled()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn never_polled_subscriber_does_not_stall_and_drop_unsubscribes() {
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model, "done")
        },
    );
    let agent = agent_with_stream(stream_fn, Vec::new());
    let subscription = agent.subscribe(1);
    let dropped = agent.subscribe(1);
    drop(dropped);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    handle.await;
    assert!(!agent.state().is_streaming);
    drop(subscription);
}

/// Dropping the last `Agent` owner closes every subscriber queue: parked
/// wakers wake, buffered items drain in order before the stream ends, an
/// overflowed queue yields its single `Lagged` first, and a surviving clone
/// keeps the stream open.
#[tokio::test(flavor = "current_thread")]
async fn subscription_drains_and_wakes_on_last_owner_drop() {
    // Part 1: an active run; the parked waker wakes on drop and the closed
    // stream ends instead of parking forever.
    let notify = Arc::new(Notify::new());
    let notify_tool = Arc::clone(&notify);
    let tool = Arc::new(FnTool {
        declaration: text_tool("wait", "wait"),
        run: Arc::new(move |_call| {
            let notify = Arc::clone(&notify_tool);
            stream::once(async move {
                notify.notified().await;
                ToolRunEvent::Finished(Ok(AgentToolResult::text("done")))
            })
            .boxed()
        }),
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                tool_call_stream(model, tool_call("call-wait", "wait"))
            } else {
                text_stream(model, "done")
            }
        },
    );
    let agent = Arc::new(agent_with_stream(stream_fn, vec![tool]));
    let mut subscription = agent.subscribe(64);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    for _ in 0..100 {
        if agent.state().pending_tool_calls == ["call-wait"] {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(agent.state().pending_tool_calls, ["call-wait"]);
    let mut buffered = 0usize;
    while let Some(Some(item)) = subscription.next().now_or_never() {
        item.expect("no lag at capacity 64");
        buffered += 1;
    }
    assert!(buffered > 0, "the active run must have buffered events");

    let wake_count = Arc::new(crate::support::CountWake::default());
    let waker = std::task::Waker::from(wake_count.clone());
    let mut cx = std::task::Context::from_waker(&waker);
    assert!(matches!(
        futures::Stream::poll_next(std::pin::Pin::new(&mut subscription), &mut cx),
        std::task::Poll::Pending
    ));
    drop(agent);
    assert!(
        wake_count.0.load(Ordering::SeqCst) > 0,
        "dropping the last owner must wake the parked subscriber"
    );
    assert!(matches!(
        futures::Stream::poll_next(std::pin::Pin::new(&mut subscription), &mut cx),
        std::task::Poll::Ready(None)
    ));
    tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("dropping the owner releases the run");

    // Part 2: an idle agent with undrained events; the buffered items drain
    // in order before the stream yields None.
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model, "done")
        },
    );
    let agent = Arc::new(agent_with_stream(stream_fn, Vec::new()));
    let mut subscription = agent.subscribe(64);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    handle.await;
    drop(agent);
    let mut drained = Vec::new();
    while let Some(item) = tokio::time::timeout(Duration::from_secs(1), subscription.next())
        .await
        .expect("the closed stream must terminate")
    {
        drained.push(item.expect("no lag at capacity 64"));
    }
    assert!(
        matches!(drained.first(), Some(ovo_agent::AgentEvent::AgentStart)),
        "buffered events must survive the drop in order, got {drained:?}"
    );
    assert!(
        matches!(drained.last(), Some(ovo_agent::AgentEvent::AgentEnd { .. })),
        "the full completed run must drain before None, got {drained:?}"
    );

    // Part 3: an overflowed queue yields exactly one Lagged before None.
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model, "done")
        },
    );
    let agent = Arc::new(agent_with_stream(stream_fn, Vec::new()));
    let mut subscription = agent.subscribe(1);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    handle.await;
    drop(agent);
    let first = tokio::time::timeout(Duration::from_secs(1), subscription.next())
        .await
        .expect("lagged item")
        .expect("lagged item");
    assert!(matches!(first, Err(ovo_agent::Lagged { capacity: 1 })));
    assert!(
        tokio::time::timeout(Duration::from_secs(1), subscription.next())
            .await
            .expect("stream end")
            .is_none(),
        "the overflowed stream must end right after its single Lagged"
    );

    // Part 4: a surviving second owner keeps the stream open; the final drop
    // closes it.
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model, "done")
        },
    );
    let agent = Arc::new(agent_with_stream(stream_fn, Vec::new()));
    let second = Arc::clone(&agent);
    let mut subscription = agent.subscribe(64);
    drop(agent);
    assert!(
        subscription.next().now_or_never().is_none(),
        "a surviving owner must keep the subscription open"
    );
    let handle = second
        .prompt(vec![user_text("hi")])
        .expect("the surviving owner still runs");
    handle.await;
    assert!(
        subscription.next().now_or_never().is_some(),
        "events must still flow while an owner survives"
    );
    drop(second);
    let mut rest = Vec::new();
    while let Some(item) = tokio::time::timeout(Duration::from_secs(1), subscription.next())
        .await
        .expect("the final drop must close the stream")
    {
        rest.push(item.expect("no lag at capacity 64"));
    }
    assert!(
        rest.iter()
            .any(|event| matches!(event, ovo_agent::AgentEvent::AgentEnd { .. })),
        "the remaining run events must drain before None, got {rest:?}"
    );
}

struct LateUpdateTool;
impl AgentTool for LateUpdateTool {
    fn tool(&self) -> &Tool {
        static TOOL: std::sync::OnceLock<Tool> = std::sync::OnceLock::new();
        TOOL.get_or_init(|| text_tool("late", "late"))
    }
    fn label(&self) -> &str {
        "late"
    }
    fn execute(&self, _call: ToolCallRequest) -> ToolRun {
        stream::iter(vec![
            ToolRunEvent::Finished(Ok(AgentToolResult::text("done"))),
            ToolRunEvent::Update(AgentToolResult::text("late")),
        ])
        .boxed()
    }
}

#[tokio::test(flavor = "current_thread")]
async fn late_tool_updates_after_finished_are_not_emitted() {
    let tool = Arc::new(LateUpdateTool);
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                tool_call_stream(model, tool_call("call-1", "late"))
            } else {
                text_stream(model, "done")
            }
        },
    );
    let agent = agent_with_stream(stream_fn, vec![tool]);
    let mut subscription = agent.subscribe(32);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    let finished = tokio::time::timeout(Duration::from_secs(1), handle).await;
    if finished.is_err() {
        let mut events = Vec::new();
        while let Some(Some(event)) = subscription.next().now_or_never() {
            events.push(format!("{event:?}"));
        }
        panic!(
            "run did not finish; state {:?}; events {events:?}",
            agent.state()
        );
    }
    let mut update_count = 0;
    while let Some(Some(event)) = subscription.next().now_or_never() {
        if matches!(event, Ok(ovo_agent::AgentEvent::ToolExecutionUpdate { .. })) {
            update_count += 1;
        }
    }
    assert_eq!(update_count, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn pending_tool_calls_are_visible_during_tool_execution() {
    let notify = Arc::new(Notify::new());
    let notify_tool = Arc::clone(&notify);
    let tool = Arc::new(FnTool {
        declaration: text_tool("wait", "wait"),
        run: Arc::new(move |_call| {
            let notify = Arc::clone(&notify_tool);
            stream::once(async move {
                notify.notified().await;
                ToolRunEvent::Finished(Ok(AgentToolResult::text("done")))
            })
            .boxed()
        }),
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                tool_call_stream(model, tool_call("call-wait", "wait"))
            } else {
                text_stream(model, "done")
            }
        },
    );
    let agent = agent_with_stream(stream_fn, vec![tool]);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    for _ in 0..100 {
        if agent.state().pending_tool_calls == ["call-wait"] {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(agent.state().pending_tool_calls, ["call-wait"]);
    notify.notify_waiters();
    handle.await;
    assert!(agent.state().pending_tool_calls.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn agent_drop_aborts_driver_task() {
    let live = Arc::new(AtomicUsize::new(0));
    let live_spawn = Arc::clone(&live);
    let spawn = Arc::new(move |task: BoxFuture<'static, ()>| {
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        live_spawn.fetch_add(1, Ordering::SeqCst);
        let guard = Guard(Arc::clone(&live_spawn));
        tokio::spawn(async move {
            let _guard = guard;
            task.await;
        });
    });
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, options: SimpleStreamOptions| {
            let (_sender, stream) = AssistantStream::channel(base_message(model), 4);
            let _ = options;
            Ok(stream)
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    let agent = Agent::new(options, spawn);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    for _ in 0..100 {
        if live.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    drop(agent);
    for _ in 0..100 {
        if live.load(Ordering::SeqCst) == 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(live.load(Ordering::SeqCst), 0);
    tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("dropped agent left RunHandle pending");
}

struct SlowBeforeHooks {
    block: bool,
}
impl AgentHooks for SlowBeforeHooks {
    fn before_tool_call<'a>(
        &'a self,
        _ctx: BeforeToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<BeforeToolCallResult>> {
        let block = self.block;
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let mut result = BeforeToolCallResult::new();
            result.block = block;
            result.reason = block.then(|| "blocked".to_owned());
            result.terminate = false;
            Some(result)
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn tool_duration_excludes_before_hook_and_blocked_calls_have_none() {
    let tool = Arc::new(FnTool {
        declaration: text_tool("sleep", "sleep"),
        run: Arc::new(move |_call| {
            stream::once(async move {
                tokio::time::sleep(Duration::from_millis(30)).await;
                ToolRunEvent::Finished(Ok(AgentToolResult::text("done")))
            })
            .boxed()
        }),
    });
    let tools = vec![tool as Arc<dyn AgentTool>];
    let assistant = base_message(&model());
    let context = ovo_agent::AgentContext::new(Vec::new(), tools.clone());
    let hooks = SlowBeforeHooks { block: false };
    let outcome = run_tool_call(
        &tool_call("duration", "sleep"),
        ovo_agent::RunToolCallOptions::new(
            &tools,
            &assistant,
            &context,
            &hooks,
            CancellationToken::new(),
        ),
    )
    .await;
    let duration = outcome.duration_ms.expect("duration");
    assert!((25..100).contains(&duration), "duration was {duration}");

    let hooks = SlowBeforeHooks { block: true };
    let blocked = run_tool_call(
        &tool_call("blocked", "sleep"),
        RunToolCallOptions::new(
            &tools,
            &assistant,
            &context,
            &hooks,
            CancellationToken::new(),
        ),
    )
    .await;
    assert!(blocked.is_error);
    assert_eq!(blocked.duration_ms, None);
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the StreamFn closure shape requires the Result"
)]
fn two_tool_stream(model: &Model) -> Result<AssistantStream, ovo_agent::RunFailure> {
    let (mut sender, stream) = AssistantStream::channel(base_message(model), 32);
    tokio::spawn(async move {
        let _ = sender.start().await;
        if let Ok(index) = sender
            .toolcall_start(tool_call("call-a", "emitter-a"))
            .await
        {
            let _ = sender.toolcall_end(index).await;
        }
        if let Ok(index) = sender
            .toolcall_start(tool_call("call-b", "emitter-b"))
            .await
        {
            let _ = sender.toolcall_end(index).await;
        }
        let _ = sender.done(DoneReason::ToolUse).await;
    });
    Ok(stream)
}

fn updating_tool(name: &str) -> Arc<dyn AgentTool> {
    Arc::new(FnTool {
        declaration: text_tool(name, name),
        run: Arc::new(|_call| {
            stream::iter(vec![
                ToolRunEvent::Update(AgentToolResult::text("progress")),
                ToolRunEvent::Finished(Ok(AgentToolResult::text("done"))),
            ])
            .boxed()
        }),
    })
}

#[tokio::test(flavor = "current_thread")]
async fn two_concurrently_emitting_parallel_tools_both_make_progress() {
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                two_tool_stream(model)
            } else {
                text_stream(model, "done")
            }
        },
    );
    let agent = agent_with_stream(
        stream_fn,
        vec![updating_tool("emitter-a"), updating_tool("emitter-b")],
    );
    let mut subscription = agent.subscribe(64);
    let handle = agent.prompt(vec![user_text("hi")]).expect("prompt");
    tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("parallel emitters stalled");
    let mut updated = Vec::new();
    while let Some(Some(event)) = subscription.next().now_or_never() {
        if let Ok(ovo_agent::AgentEvent::ToolExecutionUpdate { tool_call_id, .. }) = event {
            updated.push(tool_call_id);
        }
    }
    assert!(updated.contains(&"call-a".to_owned()));
    assert!(updated.contains(&"call-b".to_owned()));
}

#[tokio::test(flavor = "current_thread")]
async fn run_tool_call_passes_caller_signal_to_tool() {
    let seen = Arc::new(Mutex::new(None));
    let seen_tool = Arc::clone(&seen);
    let tool = Arc::new(FnTool {
        declaration: text_tool("signal", "signal"),
        run: Arc::new(move |call| {
            *seen_tool.lock().expect("signal") = Some(call.signal.clone());
            stream::once(async move {
                call.signal.cancelled().await;
                ToolRunEvent::Finished(Err(ovo_agent::ToolError::new("aborted")))
            })
            .boxed()
        }),
    });
    let tools: Vec<Arc<dyn AgentTool>> = vec![tool];
    let assistant: AssistantMessage = serde_json::from_value(json!({
        "role":"assistant","content":[],"api":"faux","provider":"faux","model":"faux-1",
        "usage":serde_json::to_value(zero_usage()).expect("usage"),"stopReason":"toolUse","timestamp":0
    }))
    .expect("assistant");
    let context = ovo_agent::AgentContext::new(Vec::new(), tools.clone());
    let hooks = ovo_agent::NoHooks;
    let token = CancellationToken::new();
    let outcome = tokio::spawn({
        let token = token.clone();
        async move {
            run_tool_call(
                &tool_call("signal-call", "signal"),
                RunToolCallOptions::new(&tools, &assistant, &context, &hooks, token),
            )
            .await
        }
    });
    for _ in 0..20 {
        if seen.lock().expect("signal").is_some() {
            break;
        }
        tokio::task::yield_now().await;
    }
    token.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(1), outcome)
        .await
        .expect("tool did not observe caller cancellation")
        .expect("join");
    assert!(outcome.is_error);
    assert!(
        seen.lock()
            .expect("signal")
            .as_ref()
            .expect("signal")
            .is_cancelled()
    );
}

struct GatedListener {
    gate_tool: Arc<Notify>,
    gate_end: Arc<Notify>,
    end_started: Arc<AtomicUsize>,
    seen_tool_gate: Arc<AtomicUsize>,
    events: Arc<Mutex<Vec<String>>>,
}

impl ovo_agent::AgentListener for GatedListener {
    fn on_event<'a>(&'a self, event: &'a ovo_agent::AgentEvent) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let name = match event {
                ovo_agent::AgentEvent::AgentStart => "agent_start",
                ovo_agent::AgentEvent::TurnStart => "turn_start",
                ovo_agent::AgentEvent::TurnEnd { .. } => "turn_end",
                ovo_agent::AgentEvent::AgentEnd { .. } => "agent_end",
                ovo_agent::AgentEvent::MessageStart { .. } => "message_start",
                ovo_agent::AgentEvent::MessageUpdate { .. } => "message_update",
                ovo_agent::AgentEvent::MessageEnd { message } => match message {
                    AgentMessage::Assistant(assistant)
                        if assistant.content.iter().any(|block| {
                            matches!(
                                block,
                                ovo_ai::types::content::AssistantContentBlock::ToolCall(_)
                            )
                        }) =>
                    {
                        self.seen_tool_gate.fetch_add(1, Ordering::SeqCst);
                        self.events
                            .lock()
                            .expect("events")
                            .push("message_end_tool".to_owned());
                        self.gate_tool.notified().await;
                        "message_end_tool_after"
                    }
                    AgentMessage::Assistant(_) => "message_end_assistant",
                    AgentMessage::User(_) => "message_end_user",
                    AgentMessage::ToolResult(_) => "message_end_tool_result",
                    _ => "message_end_other",
                },
                ovo_agent::AgentEvent::ToolExecutionStart { .. } => "tool_execution_start",
                ovo_agent::AgentEvent::ToolExecutionUpdate { .. } => "tool_execution_update",
                ovo_agent::AgentEvent::ToolExecutionEnd { .. } => "tool_execution_end",
                _ => "other",
            };
            self.events.lock().expect("events").push(name.to_owned());
            if matches!(event, ovo_agent::AgentEvent::AgentEnd { .. }) {
                self.end_started.fetch_add(1, Ordering::SeqCst);
                self.gate_end.notified().await;
            }
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn awaited_listener_backpressures_loop_and_idle() {
    let model = model();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_clone = Arc::clone(&calls);
    let model_clone = model.clone();
    let stream_fn = Arc::new(
        move |_model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            let call = calls_clone.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                tool_call_stream(&model_clone, tool_call("call-1", "noop"))
            } else {
                text_stream(&model_clone, "done")
            }
        },
    );
    let tool = Arc::new(FnTool {
        declaration: text_tool("noop", "noop"),
        run: Arc::new(|_call| {
            stream::once(async { ToolRunEvent::Finished(Ok(AgentToolResult::text("ok"))) }).boxed()
        }),
    });
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model);
    options.initial_state.tools = vec![tool];
    let gate_tool = Arc::new(Notify::new());
    let gate_end = Arc::new(Notify::new());
    let end_started = Arc::new(AtomicUsize::new(0));
    let seen_tool_gate = Arc::new(AtomicUsize::new(0));
    let events = Arc::new(Mutex::new(Vec::new()));
    options.listener = Some(Arc::new(GatedListener {
        gate_tool: Arc::clone(&gate_tool),
        gate_end: Arc::clone(&gate_end),
        end_started: Arc::clone(&end_started),
        seen_tool_gate: Arc::clone(&seen_tool_gate),
        events: Arc::clone(&events),
    }));
    let agent = Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    );
    let handle = agent.prompt(vec![user_text("start")]).expect("prompt");
    for _ in 0..100 {
        if seen_tool_gate.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(seen_tool_gate.load(Ordering::SeqCst), 1);
    assert!(agent.state().is_streaming);
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    gate_tool.notify_one();
    for _ in 0..100 {
        if end_started.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(end_started.load(Ordering::SeqCst), 1);
    assert!(
        agent.state().is_streaming,
        "a run whose agent_end listener is still gated counts as streaming"
    );
    let idle = agent.wait_for_idle();
    futures::pin_mut!(idle);
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut idle)
            .await
            .is_err()
    );
    gate_end.notify_one();
    tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("run completion");
    assert!(
        !agent.state().is_streaming,
        "streaming flips off only once the agent_end listener settles"
    );

    let events = events.lock().expect("events").clone();
    let first_tool_end = events
        .iter()
        .position(|event| event == "message_end_tool")
        .expect("tool message end");
    let second_start = events
        .iter()
        .enumerate()
        .skip(first_tool_end + 1)
        .find_map(|(index, event)| (event == "message_start").then_some(index))
        .expect("later message start");
    assert!(first_tool_end < second_start);
    assert!(
        events
            .iter()
            .any(|event| event == "message_end_tool_result")
    );
    assert_eq!(events.last().map(String::as_str), Some("agent_end"));
}

/// Two `wait_for_idle` waiters in separate tasks both wake when the run
/// completes (the single-waker `AtomicWaker` design woke only the last one).
#[tokio::test(flavor = "current_thread")]
async fn two_concurrent_waiters_both_wake() {
    every_waiter_wakes(2).await;
}

/// Many `wait_for_idle` waiters in separate tasks all wake when the run
/// completes.
#[tokio::test(flavor = "current_thread")]
async fn many_concurrent_waiters_all_wake() {
    every_waiter_wakes(16).await;
}

async fn every_waiter_wakes(waiters: usize) {
    let release: Arc<Mutex<Option<tokio::sync::oneshot::Receiver<()>>>> =
        Arc::new(Mutex::new(None));
    let release_for_fn = Arc::clone(&release);
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
            let release_rx = release_for_fn.lock().expect("release").take();
            tokio::spawn(async move {
                if let Some(rx) = release_rx {
                    let _ = rx.await;
                }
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
        },
    );
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    *release.lock().expect("release") = Some(release_rx);

    let agent = Arc::new(agent_with_stream(stream_fn, Vec::new()));
    let handle = agent.prompt_text("hi", Vec::new()).expect("prompt");

    let mut joins: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    for _ in 0..waiters {
        let agent = Arc::clone(&agent);
        joins.push(tokio::spawn(async move {
            agent.wait_for_idle().await;
        }));
    }
    joins.push(tokio::spawn(async move {
        handle.await;
    }));

    // Let every spawned waiter poll and register before the run can finish.
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }

    let _ = release_tx.send(());

    tokio::time::timeout(Duration::from_secs(5), async {
        for join in joins {
            join.await.expect("waiter task");
        }
    })
    .await
    .expect("all waiters woke within 5s");

    assert!(!agent.state().is_streaming);
}

#[tokio::test(flavor = "current_thread")]
async fn direct_message_and_tail_queries() {
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            text_stream(model, "unused")
        },
    );
    let agent = agent_with_stream(stream_fn, Vec::new());
    agent.replace_messages(Vec::new());
    assert!(agent.messages().is_empty());
    assert_eq!(agent.last_message(), None);
    assert_eq!(agent.last_assistant_text(), None);

    let assistant_with = |text: &str, stop_reason: ovo_ai::types::content::StopReason| {
        let mut assistant = base_message(&model());
        assistant.content = vec![ovo_ai::types::content::AssistantContentBlock::Text(
            ovo_ai::types::content::TextContent {
                text: text.to_owned(),
                text_signature: None,
            },
        )];
        assistant.stop_reason = stop_reason;
        AgentMessage::Assistant(Box::new(assistant))
    };

    let earlier = assistant_with(
        "  earlier answer \u{00a0}",
        ovo_ai::types::content::StopReason::Stop,
    );
    let trailing_user = user_text("follow-up");
    agent.replace_messages(vec![earlier.clone(), trailing_user.clone()]);
    assert_eq!(
        agent.messages(),
        vec![earlier.clone(), trailing_user.clone()]
    );
    assert_eq!(agent.last_message(), Some(trailing_user.clone()));
    assert_eq!(
        agent.last_assistant_text().as_deref(),
        Some("earlier answer")
    );

    let blank_stop = assistant_with(" \t\n ", ovo_ai::types::content::StopReason::Stop);
    agent.replace_messages(vec![earlier.clone(), blank_stop.clone()]);
    assert_eq!(agent.last_message(), Some(blank_stop));
    assert_eq!(agent.last_assistant_text(), None);

    let blank_tool = assistant_with("   ", ovo_ai::types::content::StopReason::ToolUse);
    agent.replace_messages(vec![earlier, blank_tool.clone(), trailing_user.clone()]);
    assert_eq!(agent.last_message(), Some(trailing_user));
    assert_eq!(
        agent.last_assistant_text().as_deref(),
        Some("earlier answer")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn queued_run_keeps_its_start_snapshot() {
    let seen_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_for_stream = Arc::clone(&seen_prompts);
    let stream_fn: Arc<dyn ovo_agent::StreamFn> = Arc::new(
        move |model: &Model, context: TranscriptContext, _options: SimpleStreamOptions| {
            let texts = context
                .messages()
                .iter()
                .filter_map(|message| match message {
                    ovo_ai::types::message::Message::User(user) => match &user.content {
                        ovo_ai::types::content::TextOrBlocksWithImages::Text(text) => {
                            Some(text.clone())
                        }
                        _ => None,
                    },
                    _ => None,
                })
                .collect::<Vec<_>>();
            *seen_for_stream.lock().expect("seen") = texts;
            text_stream(model, "ok")
        },
    );

    let pending_task: Arc<Mutex<Option<BoxFuture<'static, ()>>>> = Arc::new(Mutex::new(None));
    let pending_for_spawn = Arc::clone(&pending_task);
    let mut options = AgentOptions::new(Arc::clone(&stream_fn));
    options.initial_state.model = Some(model());
    options.initial_state.messages = vec![user_text("before-prompt")];
    let agent = Agent::new(
        options,
        Arc::new(move |task| {
            *pending_for_spawn.lock().expect("pending") = Some(task);
        }),
    );

    let handle = agent.prompt(vec![user_text("prompt-msg")]).expect("prompt");
    agent.replace_messages(vec![user_text("mutated-before-poll")]);
    let task = pending_task.lock().expect("pending").take().expect("task");
    tokio::spawn(task);
    handle.await;
    assert_eq!(
        *seen_prompts.lock().expect("seen"),
        vec!["before-prompt", "prompt-msg"]
    );

    seen_prompts.lock().expect("seen").clear();
    agent.replace_messages(vec![user_text("before-continue")]);
    let handle = agent.continue_run().expect("continue");
    agent.replace_messages(vec![user_text("mutated-continue")]);
    let task = pending_task.lock().expect("pending").take().expect("task");
    tokio::spawn(task);
    handle.await;
    assert_eq!(*seen_prompts.lock().expect("seen"), vec!["before-continue"]);
}

#[tokio::test(flavor = "current_thread")]
async fn empty_loadout_removes_previous_declaration() {
    let seen_tools = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let seen_for_stream = Arc::clone(&seen_tools);
    let stream_fn: Arc<dyn ovo_agent::StreamFn> = Arc::new(
        move |model: &Model, context: TranscriptContext, _options: SimpleStreamOptions| {
            let names = ovo_ai::transcript::get_current_tools(context.messages())
                .into_iter()
                .map(|tool| tool.name)
                .collect::<Vec<_>>();
            seen_for_stream.lock().expect("seen").push(names);
            text_stream(model, "ok")
        },
    );
    let alpha = Arc::new(FnTool {
        declaration: text_tool("alpha", "alpha"),
        run: Arc::new(|_call| {
            stream::once(async { ToolRunEvent::Finished(Ok(AgentToolResult::text("done"))) })
                .boxed()
        }),
    });
    let agent = agent_with_stream(stream_fn, vec![alpha]);
    agent.set_tools(Vec::new());

    agent.prompt(vec![user_text("first")]).expect("first").await;
    let first_messages = agent.messages();
    let removals = first_messages
        .iter()
        .filter_map(|message| match message {
            AgentMessage::System(system) => system.tools_removed.as_ref(),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        removals.len(),
        1,
        "expected one removal delta: {first_messages:?}"
    );
    assert_eq!(
        removals[0]
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>(),
        vec!["alpha"]
    );
    assert!(
        first_messages
            .iter()
            .filter_map(|message| match message {
                AgentMessage::System(system) => Some(system),
                _ => None,
            })
            .skip(1)
            .all(|system| system.tools_added.is_none()),
        "removal system message must not re-add tools"
    );
    assert_eq!(
        *seen_tools.lock().expect("seen"),
        vec![Vec::<String>::new()]
    );

    let system_count_before = first_messages
        .iter()
        .filter(|message| matches!(message, AgentMessage::System(_)))
        .count();
    let mut sub = agent.subscribe(32);
    agent
        .prompt(vec![user_text("second")])
        .expect("second")
        .await;
    let second_messages = agent.messages();
    let system_count_after = second_messages
        .iter()
        .filter(|message| matches!(message, AgentMessage::System(_)))
        .count();
    assert_eq!(
        system_count_after, system_count_before,
        "second unchanged prompt must not emit another system delta"
    );
    let mut agent_end_roles = None;
    while let Some(Some(event)) = sub.next().now_or_never() {
        if let Ok(ovo_agent::AgentEvent::AgentEnd { messages }) = event {
            agent_end_roles = Some(
                messages
                    .iter()
                    .map(|m| m.role().to_owned())
                    .collect::<Vec<_>>(),
            );
        }
    }
    assert_eq!(
        agent_end_roles,
        Some(vec!["user".to_owned(), "assistant".to_owned()])
    );
    assert_eq!(
        *seen_tools.lock().expect("seen"),
        vec![Vec::<String>::new(), Vec::<String>::new()]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn listener_observes_each_partial_and_one_final() {
    use std::sync::OnceLock;

    fn assistant_text(message: &AgentMessage) -> String {
        match message {
            AgentMessage::Assistant(assistant) => {
                ovo_ai::text::content_text_blocks(&assistant.content, "")
            }
            _ => String::new(),
        }
    }

    type ObservedEvents = Arc<Mutex<Vec<(String, String, Option<String>)>>>;

    struct PartialListener {
        agent: Arc<OnceLock<Arc<Agent>>>,
        abort_on_text: Option<&'static str>,
        observed: ObservedEvents,
    }

    impl ovo_agent::AgentListener for PartialListener {
        fn on_event<'a>(&'a self, event: &'a ovo_agent::AgentEvent) -> BoxFuture<'a, ()> {
            Box::pin(async move {
                let streaming_text = self
                    .agent
                    .get()
                    .and_then(|agent| agent.state().streaming_message)
                    .map(|msg| assistant_text(&msg));
                let entry = match event {
                    ovo_agent::AgentEvent::MessageStart { message }
                        if matches!(message, AgentMessage::Assistant(_)) =>
                    {
                        Some(("start".to_owned(), assistant_text(message), streaming_text))
                    }
                    ovo_agent::AgentEvent::MessageUpdate { message, .. } => {
                        let text = assistant_text(message);
                        if self.abort_on_text == Some(text.as_str())
                            && let Some(agent) = self.agent.get()
                        {
                            agent.abort();
                        }
                        Some(("update".to_owned(), text, streaming_text))
                    }
                    ovo_agent::AgentEvent::MessageEnd { message }
                        if matches!(message, AgentMessage::Assistant(_)) =>
                    {
                        Some(("end".to_owned(), assistant_text(message), streaming_text))
                    }
                    _ => None,
                };
                if let Some(entry) = entry {
                    self.observed.lock().expect("observed").push(entry);
                }
            })
        }
    }

    struct CaptureContextHooks {
        captured: Arc<Mutex<Option<Vec<AgentMessage>>>>,
    }

    impl AgentHooks for CaptureContextHooks {
        fn finish_turn<'a>(
            &'a self,
            turn: ovo_agent::AgentTurnContext<'a>,
            _signal: &'a CancellationToken,
        ) -> BoxFuture<'a, Option<ovo_agent::AgentTurnDecision>> {
            *self.captured.lock().expect("captured") = Some(turn.context.messages.clone());
            Box::pin(async { None })
        }
    }

    // Part 1: multi-delta stream.
    let agent_slot = Arc::new(OnceLock::new());
    let observed = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::new(Mutex::new(None));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
            tokio::spawn(async move {
                let _ = sender.start().await;
                if let Ok(index) = sender.text_start().await {
                    let _ = sender.text_delta(index, "hel").await;
                    let _ = sender.text_delta(index, "lo").await;
                    let _ = sender
                        .text_end(
                            index,
                            ovo_ai::types::content::TextContent {
                                text: "hello".to_owned(),
                                text_signature: None,
                            },
                        )
                        .await;
                }
                let _ = sender.done(DoneReason::Stop).await;
            });
            Ok(stream)
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    options.hooks = Arc::new(CaptureContextHooks {
        captured: Arc::clone(&captured),
    });
    options.listener = Some(Arc::new(PartialListener {
        agent: Arc::clone(&agent_slot),
        abort_on_text: None,
        observed: Arc::clone(&observed),
    }));
    let agent = Arc::new(Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    ));
    let _ = agent_slot.set(Arc::clone(&agent));
    agent.prompt(vec![user_text("go")]).expect("prompt").await;

    let observed_rows = observed.lock().expect("observed").clone();
    assert_eq!(
        observed_rows,
        vec![
            ("start".to_owned(), String::new(), Some(String::new())),
            ("update".to_owned(), String::new(), Some(String::new())),
            (
                "update".to_owned(),
                "hel".to_owned(),
                Some("hel".to_owned())
            ),
            (
                "update".to_owned(),
                "hello".to_owned(),
                Some("hello".to_owned())
            ),
            (
                "update".to_owned(),
                "hello".to_owned(),
                Some("hello".to_owned())
            ),
            ("end".to_owned(), "hello".to_owned(), None),
        ]
    );
    for messages in [
        agent.messages(),
        captured
            .lock()
            .expect("captured")
            .clone()
            .expect("captured"),
    ] {
        let assistants = messages
            .iter()
            .filter(|msg| matches!(msg, AgentMessage::Assistant(_)))
            .collect::<Vec<_>>();
        assert_eq!(assistants.len(), 1, "expected one assistant: {messages:?}");
        assert_eq!(assistant_text(assistants[0]), "hello");
    }
    let last = agent.last_message().expect("last message");
    assert!(matches!(
        &last,
        AgentMessage::Assistant(a) if a.stop_reason == ovo_ai::types::content::StopReason::Stop
    ));
    assert_eq!(assistant_text(&last), "hello");

    // Part 2: abort after partial.
    let agent_slot = Arc::new(OnceLock::new());
    let observed = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::new(Mutex::new(None));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, options: SimpleStreamOptions| {
            let (mut sender, stream) = AssistantStream::channel(base_message(model), 16);
            let signal = options.base.signal.clone().expect("run signal");
            tokio::spawn(async move {
                let _ = sender.start().await;
                if let Ok(index) = sender.text_start().await {
                    let _ = sender.text_delta(index, "part").await;
                }
                signal.cancelled().await;
                let _ = sender
                    .error(
                        ovo_ai::stream::ErrorReason::Aborted,
                        "Operation aborted".to_owned(),
                    )
                    .await;
            });
            Ok(stream)
        },
    );
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state.model = Some(model());
    options.hooks = Arc::new(CaptureContextHooks {
        captured: Arc::clone(&captured),
    });
    options.listener = Some(Arc::new(PartialListener {
        agent: Arc::clone(&agent_slot),
        abort_on_text: Some("part"),
        observed: Arc::clone(&observed),
    }));
    let agent = Arc::new(Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    ));
    let _ = agent_slot.set(Arc::clone(&agent));
    agent.prompt(vec![user_text("go")]).expect("prompt").await;

    let observed_rows = observed.lock().expect("observed").clone();
    assert_eq!(
        observed_rows,
        vec![
            ("start".to_owned(), String::new(), Some(String::new())),
            ("update".to_owned(), String::new(), Some(String::new())),
            (
                "update".to_owned(),
                "part".to_owned(),
                Some("part".to_owned())
            ),
            ("end".to_owned(), "part".to_owned(), None),
        ]
    );
    for messages in [
        agent.messages(),
        captured
            .lock()
            .expect("captured")
            .clone()
            .expect("captured"),
    ] {
        let assistants = messages
            .iter()
            .filter(|msg| matches!(msg, AgentMessage::Assistant(_)))
            .collect::<Vec<_>>();
        assert_eq!(
            assistants.len(),
            1,
            "expected one aborted assistant: {messages:?}"
        );
        assert_eq!(assistant_text(assistants[0]), "part");
        assert!(matches!(
            assistants[0],
            AgentMessage::Assistant(a) if a.stop_reason == ovo_ai::types::content::StopReason::Aborted
        ));
    }
}
