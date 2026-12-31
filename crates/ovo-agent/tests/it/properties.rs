//! Property tests for loop event structure and cancellation/drop cleanup.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::stream::{self, StreamExt};
use ovo_agent::{
    AgentContext, AgentEvent, AgentHooks, AgentLoopConfig, AgentMessage, AgentTool,
    AgentToolResult, ToolCallRequest, ToolExecutionMode, ToolRun, ToolRunEvent, agent_loop,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::stream::{AssistantStream, DoneReason, ErrorReason};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::{AssistantContentBlock, StopReason, ToolCall};
use ovo_ai::types::message::{AssistantMessage, UserMessage};
use ovo_ai::types::model::Model;
use ovo_ai::types::tool::Tool;
use proptest::prelude::*;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::support::zero_usage;

#[derive(Clone, Copy, Debug)]
enum Injection {
    None,
    Steering,
    FollowUp,
}

#[derive(Clone, Debug)]
struct ToolSpec {
    index: usize,
    updates: usize,
    throws: bool,
    terminate: bool,
    slow: bool,
    inject: Injection,
}

#[derive(Clone, Debug)]
enum BlockSpec {
    Text(String),
    Thinking(String),
    Tool(ToolSpec),
}

#[derive(Clone, Copy, Debug)]
enum TerminalSpec {
    Normal,
    Error,
    Length,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DropAt {
    Event(usize),
    FirstToolUpdate,
}

#[derive(Clone, Debug)]
struct CaseSpec {
    blocks: Vec<BlockSpec>,
    terminal: TerminalSpec,
    cancel_after: Option<usize>,
    drop_after: Option<DropAt>,
    parallel: bool,
}

fn injection_strategy() -> impl Strategy<Value = Injection> {
    prop_oneof![
        4 => Just(Injection::None),
        1 => Just(Injection::Steering),
        1 => Just(Injection::FollowUp),
    ]
}

fn block_strategy() -> impl Strategy<Value = BlockSpec> {
    prop_oneof![
        2 => "[a-z]{1,8}".prop_map(BlockSpec::Text),
        1 => "[a-z]{1,8}".prop_map(BlockSpec::Thinking),
        4 => (
            0usize..3,
            0usize..3,
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            injection_strategy(),
        )
            .prop_map(|(index, updates, throws, terminate, slow, inject)| {
                BlockSpec::Tool(ToolSpec { index, updates, throws, terminate, slow, inject })
            }),
    ]
}

fn terminal_strategy() -> impl Strategy<Value = TerminalSpec> {
    prop_oneof![
        5 => Just(TerminalSpec::Normal),
        2 => Just(TerminalSpec::Error),
        2 => Just(TerminalSpec::Length),
    ]
}

fn case_strategy() -> impl Strategy<Value = CaseSpec> {
    (
        prop::collection::vec(block_strategy(), 0..4),
        terminal_strategy(),
        prop::option::of(1usize..16),
        prop::option::of(1usize..16),
        any::<bool>(),
    )
        .prop_map(
            |(blocks, terminal, cancel_after, drop_after, parallel)| CaseSpec {
                blocks,
                terminal,
                cancel_after,
                drop_after: drop_after.map(DropAt::Event),
                parallel,
            },
        )
}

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

fn user(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: ovo_ai::types::content::TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 1,
    })
}

fn tool_call(call_index: usize, tool_index: usize) -> ToolCall {
    serde_json::from_value(json!({
        "type":"toolCall","id":format!("call-{call_index}"),"name":format!("tool-{tool_index}"),"arguments":{}
    }))
    .expect("tool call")
}

struct ScriptTaskGuard(Arc<AtomicUsize>);
impl Drop for ScriptTaskGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the StreamFn closure shape requires the Result"
)]
fn scripted_stream(
    model: &Model,
    blocks: Vec<BlockSpec>,
    terminal: TerminalSpec,
    script_tasks: &Arc<AtomicUsize>,
) -> Result<AssistantStream, ovo_agent::RunFailure> {
    let (mut sender, stream) = AssistantStream::channel(base_message(model), 64);
    script_tasks.fetch_add(1, Ordering::SeqCst);
    let guard = ScriptTaskGuard(Arc::clone(script_tasks));
    tokio::spawn(async move {
        let _guard = guard;
        let _ = sender.start().await;
        let mut has_tool = false;
        let mut call_index = 0usize;
        for block in blocks {
            match block {
                BlockSpec::Text(text) => {
                    if let Ok(index) = sender.text_start().await {
                        let _ = sender.text_delta(index, &text).await;
                        let _ = sender
                            .text_end(
                                index,
                                ovo_ai::types::content::TextContent {
                                    text,
                                    text_signature: None,
                                },
                            )
                            .await;
                    }
                }
                BlockSpec::Thinking(thinking) => {
                    if let Ok(index) = sender.thinking_start().await {
                        let _ = sender.thinking_delta(index, &thinking).await;
                        let _ = sender
                            .thinking_end(
                                index,
                                ovo_ai::types::content::ThinkingContent {
                                    thinking,
                                    thinking_signature: None,
                                    redacted: None,
                                },
                            )
                            .await;
                    }
                }
                BlockSpec::Tool(spec) => {
                    has_tool = true;
                    if let Ok(content_index) = sender
                        .toolcall_start(tool_call(call_index, spec.index))
                        .await
                    {
                        call_index += 1;
                        let _ = sender.toolcall_end(content_index).await;
                    }
                }
            }
        }
        match terminal {
            TerminalSpec::Normal => {
                let _ = sender
                    .done(if has_tool {
                        DoneReason::ToolUse
                    } else {
                        DoneReason::Stop
                    })
                    .await;
            }
            TerminalSpec::Error => {
                let _ = sender
                    .error(ErrorReason::Error, "scripted error".to_owned())
                    .await;
            }
            TerminalSpec::Length => {
                let _ = sender.done(DoneReason::Length).await;
            }
        }
    });
    Ok(stream)
}

fn final_text_stream(
    model: &Model,
    script_tasks: &Arc<AtomicUsize>,
) -> Result<AssistantStream, ovo_agent::RunFailure> {
    scripted_stream(
        model,
        vec![BlockSpec::Text("done".to_owned())],
        TerminalSpec::Normal,
        script_tasks,
    )
}

struct LiveGuard(Arc<AtomicUsize>);
impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Yields the pre-built items while holding the guard, so the tool counts as
/// live for the stream's whole lifetime, not only until its first item.
struct GuardedStream {
    guard: LiveGuard,
    items: stream::Iter<std::vec::IntoIter<ToolRunEvent>>,
}

impl stream::Stream for GuardedStream {
    type Item = ToolRunEvent;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        stream::Stream::poll_next(std::pin::Pin::new(&mut self.get_mut().items), cx)
    }
}

struct PropertyTool {
    declaration: Tool,
    spec: ToolSpec,
    live: Arc<AtomicUsize>,
    signals: Arc<Mutex<Vec<CancellationToken>>>,
    injected_steering: Arc<Mutex<Vec<AgentMessage>>>,
    injected_followups: Arc<Mutex<Vec<AgentMessage>>>,
}

impl AgentTool for PropertyTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }
    fn label(&self) -> &str {
        "property tool"
    }
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        self.signals
            .lock()
            .expect("signals")
            .push(call.signal.clone());
        self.live.fetch_add(1, Ordering::SeqCst);
        let guard = LiveGuard(Arc::clone(&self.live));
        let spec = self.spec.clone();
        let steering = Arc::clone(&self.injected_steering);
        let followups = Arc::clone(&self.injected_followups);
        stream::once(async move {
            if spec.slow {
                tokio::task::yield_now().await;
            }
            match spec.inject {
                Injection::None => {}
                Injection::Steering => steering
                    .lock()
                    .expect("steering")
                    .push(user("injected steering")),
                Injection::FollowUp => followups
                    .lock()
                    .expect("followups")
                    .push(user("injected follow-up")),
            }
            let mut items = Vec::new();
            for _ in 0..spec.updates {
                if spec.slow {
                    tokio::task::yield_now().await;
                }
                items.push(ToolRunEvent::Update(AgentToolResult::text("partial")));
            }
            items.push(ToolRunEvent::Finished(if spec.throws {
                Err(ovo_agent::ToolError::new("boom"))
            } else {
                let mut result = AgentToolResult::text("done");
                result.terminate = spec.terminate.then_some(true);
                Ok(result)
            }));
            GuardedStream {
                guard,
                items: stream::iter(items),
            }
        })
        .flatten()
        .boxed()
    }
}

struct PropertyHooks {
    steering: Arc<Mutex<Vec<AgentMessage>>>,
    followups: Arc<Mutex<Vec<AgentMessage>>>,
}

impl AgentHooks for PropertyHooks {
    fn get_steering_messages(&self) -> futures::future::BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async { std::mem::take(&mut *self.steering.lock().expect("steering")) })
    }
    fn get_follow_up_messages(&self) -> futures::future::BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async { std::mem::take(&mut *self.followups.lock().expect("followups")) })
    }
}

fn assistant_tool_call_count(message: &AgentMessage) -> (usize, Option<StopReason>) {
    let AgentMessage::Assistant(message) = message else {
        return (0, None);
    };
    (
        message
            .content
            .iter()
            .filter(|block| matches!(block, AssistantContentBlock::ToolCall(_)))
            .count(),
        Some(message.stop_reason),
    )
}

fn assert_event_shape(
    events: &[AgentEvent],
    complete: bool,
) -> Result<(), proptest::test_runner::TestCaseError> {
    prop_assert!(
        matches!(events.first(), Some(AgentEvent::AgentStart)),
        "first event must be agent_start"
    );
    if complete {
        prop_assert!(
            matches!(events.last(), Some(AgentEvent::AgentEnd { .. })),
            "last event must be agent_end"
        );
    }
    let mut turn_open = false;
    let mut open_message: Option<String> = None;
    let mut assistant_open = false;
    let mut assistant_end_seen = false;
    let mut expected_tool_calls = 0usize;
    let mut current_stop_reason: Option<StopReason> = None;
    let mut open_tools = HashMap::<String, usize>::new();
    let mut ended = false;
    for (event_index, event) in events.iter().enumerate() {
        prop_assert!(!ended, "event after agent_end at index {event_index}");
        match event {
            AgentEvent::AgentStart => {
                prop_assert_eq!(event_index, 0, "agent_start must be first");
                prop_assert!(!turn_open, "agent_start inside a turn");
            }
            AgentEvent::TurnStart => {
                prop_assert!(!turn_open, "nested turn_start");
                turn_open = true;
                assistant_end_seen = false;
                expected_tool_calls = 0;
                current_stop_reason = None;
                open_tools.clear();
            }
            AgentEvent::TurnEnd { tool_results, .. } => {
                prop_assert!(turn_open, "turn_end without turn_start");
                prop_assert!(open_message.is_none(), "turn_end inside a message");
                prop_assert!(!assistant_open, "turn_end inside assistant message");
                prop_assert!(open_tools.is_empty(), "turn_end with open tools");
                prop_assert_eq!(
                    tool_results.len(),
                    expected_tool_calls,
                    "tool result count must equal tool call count"
                );
                if current_stop_reason == Some(StopReason::Length) && expected_tool_calls > 0 {
                    for result in tool_results {
                        prop_assert!(result.is_error, "length-truncated calls must error");
                        let mentions_limit = result.content.iter().any(|block| match block {
                            ovo_ai::types::content::UserContentBlock::Text(text) => {
                                text.text.contains("output token limit")
                            }
                            ovo_ai::types::content::UserContentBlock::Image(_) => false,
                            _ => false,
                        });
                        prop_assert!(
                            mentions_limit,
                            "length truncation result must explain the token limit"
                        );
                    }
                }
                turn_open = false;
            }
            AgentEvent::MessageStart { message } => {
                prop_assert!(turn_open, "message_start outside turn");
                prop_assert!(open_message.is_none(), "nested message_start");
                open_message = Some(message.role().to_owned());
                if message.role() == "assistant" {
                    assistant_open = true;
                }
            }
            AgentEvent::MessageUpdate { .. } => {
                prop_assert!(assistant_open, "message_update outside assistant message");
            }
            AgentEvent::MessageEnd { message } => {
                prop_assert_eq!(
                    open_message.as_deref(),
                    Some(message.role()),
                    "message_end must pair with message_start"
                );
                if message.role() == "assistant" {
                    let (calls, stop_reason) = assistant_tool_call_count(message);
                    current_stop_reason = stop_reason;
                    expected_tool_calls =
                        if matches!(stop_reason, Some(StopReason::ToolUse | StopReason::Length)) {
                            calls
                        } else {
                            0
                        };
                    assistant_open = false;
                    assistant_end_seen = true;
                }
                open_message = None;
            }
            AgentEvent::ToolExecutionStart { tool_call_id, .. } => {
                prop_assert!(turn_open, "tool start outside turn");
                prop_assert!(
                    assistant_end_seen,
                    "tool start before assistant message_end"
                );
                prop_assert!(!assistant_open, "tool start inside assistant message");
                prop_assert!(
                    !open_tools.contains_key(tool_call_id),
                    "duplicate tool start"
                );
                open_tools.insert(tool_call_id.clone(), event_index);
            }
            AgentEvent::ToolExecutionUpdate { tool_call_id, .. } => {
                prop_assert!(
                    open_tools.contains_key(tool_call_id),
                    "tool update without start"
                );
            }
            AgentEvent::ToolExecutionEnd { tool_call_id, .. } => {
                prop_assert!(turn_open, "tool end outside turn");
                prop_assert!(assistant_end_seen, "tool end before assistant message_end");
                prop_assert!(
                    open_tools.remove(tool_call_id).is_some(),
                    "tool end without exactly one start"
                );
            }
            AgentEvent::AgentEnd { .. } => {
                prop_assert!(!turn_open, "agent_end inside turn");
                prop_assert!(open_message.is_none(), "agent_end inside message");
                prop_assert!(open_tools.is_empty(), "agent_end with open tools");
                ended = true;
            }
            _ => {}
        }
    }
    if complete {
        prop_assert!(ended, "complete stream missing agent_end");
    }
    Ok(())
}

async fn run_case(spec: CaseSpec) -> Result<(), proptest::test_runner::TestCaseError> {
    let live = Arc::new(AtomicUsize::new(0));
    let tool_signals = Arc::new(Mutex::new(Vec::new()));
    let steering = Arc::new(Mutex::new(Vec::new()));
    let followups = Arc::new(Mutex::new(Vec::new()));
    let mut seen_indices = HashSet::new();
    let mut tools: Vec<Arc<dyn AgentTool>> = Vec::new();
    for block in &spec.blocks {
        let BlockSpec::Tool(tool_spec) = block else {
            continue;
        };
        if !seen_indices.insert(tool_spec.index) {
            continue;
        }
        tools.push(Arc::new(PropertyTool {
            declaration: Tool {
                name: format!("tool-{}", tool_spec.index),
                description: "property".to_owned(),
                parameters: serde_json::from_value(json!({"type":"object"})).expect("schema"),
                constrained_sampling: None,
            },
            spec: tool_spec.clone(),
            live: Arc::clone(&live),
            signals: Arc::clone(&tool_signals),
            injected_steering: Arc::clone(&steering),
            injected_followups: Arc::clone(&followups),
        }));
    }
    let blocks = spec.blocks.clone();
    let terminal = spec.terminal;
    let script_tasks = Arc::new(AtomicUsize::new(0));
    let stream_script_tasks = Arc::clone(&script_tasks);
    let calls = Arc::new(AtomicUsize::new(0));
    let stream_fn = Arc::new(
        move |model: &Model, _context: TranscriptContext, _options: SimpleStreamOptions| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                scripted_stream(model, blocks.clone(), terminal, &stream_script_tasks)
            } else {
                final_text_stream(model, &stream_script_tasks)
            }
        },
    );
    let mut config = AgentLoopConfig::new(model());
    config.tool_execution = if spec.parallel {
        ToolExecutionMode::Parallel
    } else {
        ToolExecutionMode::Sequential
    };
    config.hooks = Arc::new(PropertyHooks {
        steering: Arc::clone(&steering),
        followups: Arc::clone(&followups),
    });
    let token = CancellationToken::new();
    let events_stream = agent_loop(
        vec![user("hi")],
        AgentContext::new(Vec::new(), tools),
        config,
        token.clone(),
        stream_fn,
    );
    let mut events_stream = Some(events_stream);
    let mut events = Vec::new();
    let mut dropped = false;
    let mut ended_naturally = false;
    while let Some(stream) = events_stream.as_mut() {
        let next = tokio::time::timeout(std::time::Duration::from_secs(1), stream.next()).await;
        let Ok(next) = next else {
            prop_assert!(
                false,
                "stream did not terminate/progress within one second; events {events:?}"
            );
            break;
        };
        let Some(event) = next else {
            ended_naturally = true;
            break;
        };
        let update = matches!(event, AgentEvent::ToolExecutionUpdate { .. });
        if update {
            prop_assert!(live.load(Ordering::SeqCst) >= 1, "no live tool at update");
        }
        let count = events.len() + 1;
        events.push(event);
        if spec.drop_after == Some(DropAt::Event(count))
            || (spec.drop_after == Some(DropAt::FirstToolUpdate) && update)
        {
            if spec.drop_after == Some(DropAt::FirstToolUpdate) {
                prop_assert_eq!(live.load(Ordering::SeqCst), 1);
                let signals = tool_signals.lock().expect("signals");
                prop_assert_eq!(signals.len(), 1);
                prop_assert!(!signals[0].is_cancelled());
            }
            dropped = true;
            drop(events_stream.take());
            break;
        }
        if spec.cancel_after == Some(count) {
            token.cancel();
        }
    }
    if spec.drop_after == Some(DropAt::FirstToolUpdate) {
        prop_assert!(dropped, "expected the first tool update");
    }
    assert_event_shape(&events, !dropped)?;
    if !dropped {
        prop_assert!(
            ended_naturally,
            "stream did not return None after agent_end"
        );
        prop_assert!(
            matches!(events.last(), Some(AgentEvent::AgentEnd { .. })),
            "cancelled or complete run must terminate with agent_end"
        );
    }
    if matches!(terminal, TerminalSpec::Length) {
        prop_assert!(
            tool_signals.lock().expect("signals").is_empty(),
            "length-truncated tool calls must never execute"
        );
    }
    if dropped {
        for _ in 0..20 {
            if live.load(Ordering::SeqCst) == 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
        prop_assert_eq!(
            live.load(Ordering::SeqCst),
            0,
            "dropping stream must drop live tools"
        );
        for _ in 0..20 {
            if script_tasks.load(Ordering::SeqCst) == 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
        prop_assert_eq!(
            script_tasks.load(Ordering::SeqCst),
            0,
            "dropping stream must leave no scripted producer task"
        );
        for signal in tool_signals.lock().expect("signals").iter() {
            prop_assert!(
                signal.is_cancelled(),
                "dropping stream must cancel tool signals"
            );
        }
    }
    Ok::<(), proptest::test_runner::TestCaseError>(())
}

fn edge_tool(index: usize, terminate: bool, inject: Injection) -> ToolSpec {
    ToolSpec {
        index,
        updates: 1,
        throws: false,
        terminate,
        slow: true,
        inject,
    }
}

fn edge_case(blocks: Vec<BlockSpec>, terminal: TerminalSpec, parallel: bool) -> CaseSpec {
    CaseSpec {
        blocks,
        terminal,
        cancel_after: None,
        drop_after: None,
        parallel,
    }
}

#[tokio::test(flavor = "current_thread")]
async fn matrix_edge_cases_are_exercised() {
    let cases = vec![
        edge_case(
            vec![
                BlockSpec::Thinking("reason".to_owned()),
                BlockSpec::Tool(edge_tool(0, false, Injection::None)),
                BlockSpec::Tool(edge_tool(1, false, Injection::None)),
            ],
            TerminalSpec::Length,
            true,
        ),
        edge_case(
            vec![
                BlockSpec::Tool(edge_tool(0, true, Injection::None)),
                BlockSpec::Tool(edge_tool(1, true, Injection::None)),
            ],
            TerminalSpec::Normal,
            true,
        ),
        edge_case(
            vec![
                BlockSpec::Tool(edge_tool(0, true, Injection::None)),
                BlockSpec::Tool(edge_tool(1, false, Injection::None)),
            ],
            TerminalSpec::Normal,
            true,
        ),
        edge_case(
            vec![BlockSpec::Tool(edge_tool(0, false, Injection::Steering))],
            TerminalSpec::Normal,
            false,
        ),
        edge_case(
            vec![BlockSpec::Tool(edge_tool(0, false, Injection::FollowUp))],
            TerminalSpec::Normal,
            false,
        ),
        edge_case(
            vec![
                BlockSpec::Text("before error".to_owned()),
                BlockSpec::Tool(edge_tool(0, false, Injection::None)),
            ],
            TerminalSpec::Error,
            false,
        ),
    ];
    for spec in cases {
        run_case(spec).await.expect("edge case");
    }

    let mut drop_at_start = edge_case(Vec::new(), TerminalSpec::Normal, false);
    drop_at_start.drop_after = Some(DropAt::Event(1));
    run_case(drop_at_start)
        .await
        .expect("drop at start edge case");

    let mut drop_inside_tool = edge_case(
        vec![BlockSpec::Tool(edge_tool(0, false, Injection::None))],
        TerminalSpec::Normal,
        false,
    );
    drop_inside_tool.drop_after = Some(DropAt::FirstToolUpdate);
    run_case(drop_inside_tool)
        .await
        .expect("drop inside tool edge case");
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::Direct(
                "proptest-regressions/properties.txt",
            ),
        )),
        ..ProptestConfig::with_cases(128)
    })]
    #[test]
    fn loop_event_shape_cancellation_and_drop_invariants(spec in case_strategy()) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        runtime.block_on(run_case(spec))?;
    }
}
