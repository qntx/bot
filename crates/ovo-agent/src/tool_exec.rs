// Ported from earendil-works/pi packages/agent/src/agent-loop.ts (MIT).
// Ported from earendil-works/pi packages/agent/src/types.ts (MIT).
//! Shared tool-call preparation, execution, and result finalization.

use std::sync::Arc;
use std::time::Instant;

use futures::StreamExt;
use futures::future::BoxFuture;
use ovo_ai::types::content::{TextContent, ToolCall, UserContentBlock};
use ovo_ai::types::message::AssistantMessage;
use ovo_schema::validate_tool_arguments;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::config::{AfterToolCallContext, AgentContext, AgentHooks, BeforeToolCallContext};
use crate::tool::{AgentTool, AgentToolResult, ToolCallRequest, ToolRunEvent};

/// Options for [`run_tool_call`].
#[non_exhaustive]
pub struct RunToolCallOptions<'a> {
    /// Tools the call resolves against.
    pub tools: &'a [Arc<dyn AgentTool>],
    /// Message passed to hooks as the issuer.
    pub assistant_message: &'a AssistantMessage,
    /// Context passed to hooks.
    pub context: &'a AgentContext,
    /// Hook collection.
    pub hooks: &'a dyn AgentHooks,
    /// Run cancellation token.
    pub signal: CancellationToken,
    /// Partial-result callback.
    pub on_update: Option<&'a (dyn Fn(&AgentToolResult) + Send + Sync)>,
}

impl std::fmt::Debug for RunToolCallOptions<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RunToolCallOptions")
            .finish_non_exhaustive()
    }
}

impl<'a> RunToolCallOptions<'a> {
    /// Construct options for one direct tool call.
    #[must_use]
    pub fn new(
        tools: &'a [Arc<dyn AgentTool>],
        assistant_message: &'a AssistantMessage,
        context: &'a AgentContext,
        hooks: &'a dyn AgentHooks,
        signal: CancellationToken,
    ) -> Self {
        Self {
            tools,
            assistant_message,
            context,
            hooks,
            signal,
            on_update: None,
        }
    }
}

/// The outcome of one direct or model-issued tool call.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AgentToolCallOutcome {
    /// Raw tool call block.
    pub tool_call: ToolCall,
    /// Final tool result.
    pub result: AgentToolResult,
    /// Whether it is an error.
    pub is_error: bool,
    /// Execution duration; absent for immediate preparation outcomes.
    pub duration_ms: Option<u64>,
}

impl serde::Serialize for AgentToolCallOutcome {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map =
            serializer.serialize_map(Some(if self.duration_ms.is_some() { 4 } else { 3 }))?;
        let mut tool_call =
            serde_json::to_value(&self.tool_call).map_err(serde::ser::Error::custom)?;
        if let Some(object) = tool_call.as_object_mut() {
            object.insert(
                String::from("type"),
                Value::String(String::from("toolCall")),
            );
        }
        map.serialize_entry("toolCall", &tool_call)?;
        map.serialize_entry("result", &self.result)?;
        map.serialize_entry("isError", &self.is_error)?;
        if let Some(duration) = self.duration_ms {
            map.serialize_entry("durationMs", &duration)?;
        }
        map.end()
    }
}

/// Run one tool call through the model-issued preparation and execution pipeline.
///
/// The call is schema-validated, passed through hooks, executed, and finalized.
/// It emits no events and adds no messages. Tool failures never reject; they
/// return `is_error: true`.
pub async fn run_tool_call(
    tool_call: &ToolCall,
    options: RunToolCallOptions<'_>,
) -> AgentToolCallOutcome {
    let preparation = prepare_tool_call(
        options.context,
        options.assistant_message,
        tool_call,
        options.hooks,
        &options.signal,
        options.tools,
    )
    .await;
    let Preparation::Prepared(prepared) = preparation else {
        let Preparation::Immediate { result, is_error } = preparation else {
            unreachable_preparation();
        };
        return AgentToolCallOutcome {
            tool_call: tool_call.clone(),
            result,
            is_error,
            duration_ms: None,
        };
    };
    let on_update = |result: AgentToolResult| {
        if let Some(callback) = options.on_update {
            callback(&result);
        }
    };
    let mut sink = CallbackUpdateSink::new(on_update);
    let executed = execute_prepared_tool_call(&prepared, &options.signal, &mut sink).await;
    finalize_executed_tool_call(
        options.context,
        options.assistant_message,
        prepared,
        executed,
        options.hooks,
        &options.signal,
    )
    .await
}

fn unreachable_preparation() -> ! {
    // The enum has only two variants; this is unreachable without unsafe or
    // a logic error in this module, and avoids exposing a panic path in API.
    std::process::abort()
}

pub(crate) enum Preparation {
    Prepared(PreparedToolCall),
    Immediate {
        result: AgentToolResult,
        is_error: bool,
    },
}

#[derive(Clone)]
pub(crate) struct PreparedToolCall {
    pub(crate) tool_call: ToolCall,
    pub(crate) tool: Arc<dyn AgentTool>,
    pub(crate) args: Value,
}

pub(crate) struct ExecutedToolCall {
    pub(crate) result: AgentToolResult,
    pub(crate) is_error: bool,
    pub(crate) duration_ms: u64,
}

pub(crate) fn create_error_tool_result(message: impl Into<String>) -> AgentToolResult {
    AgentToolResult {
        content: vec![UserContentBlock::Text(TextContent {
            text: message.into(),
            text_signature: None,
        })],
        details: Some(Value::Object(Map::new())),
        structured_content: None,
        usage: None,
        is_error: None,
        terminate: None,
    }
}

pub(crate) async fn prepare_tool_call(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_call: &ToolCall,
    hooks: &dyn AgentHooks,
    signal: &CancellationToken,
    tools: &[Arc<dyn AgentTool>],
) -> Preparation {
    if signal.is_cancelled() {
        return Preparation::Immediate {
            result: create_error_tool_result("Operation aborted"),
            is_error: true,
        };
    }
    let Some(tool) = tools
        .iter()
        .find(|tool| tool.tool().name == tool_call.name)
        .cloned()
    else {
        return Preparation::Immediate {
            result: create_error_tool_result(format!("Tool {} not found", tool_call.name)),
            is_error: true,
        };
    };

    let mut prepared_call = tool_call.clone();
    let prepared_arguments = tool.prepare_arguments(tool_call.arguments.clone());
    prepared_call.arguments = prepared_arguments;
    let mut args = match validate_tool_arguments(tool.tool(), &prepared_call) {
        Ok(arguments) => Value::Object(arguments),
        Err(error) => {
            return Preparation::Immediate {
                result: create_error_tool_result(error.to_string()),
                is_error: true,
            };
        }
    };

    let before = hooks
        .before_tool_call(
            BeforeToolCallContext {
                assistant_message,
                tool_call,
                args: &mut args,
                context: current_context,
            },
            signal,
        )
        .await;
    if signal.is_cancelled() {
        return Preparation::Immediate {
            result: create_error_tool_result("Operation aborted"),
            is_error: true,
        };
    }
    if let Some(before) = before
        && before.block
    {
        let mut result = create_error_tool_result(
            before
                .reason
                .filter(|reason| !reason.is_empty())
                .unwrap_or_else(|| String::from("Tool execution was blocked")),
        );
        if before.terminate {
            result.terminate = Some(true);
        }
        return Preparation::Immediate {
            result,
            is_error: true,
        };
    }

    Preparation::Prepared(PreparedToolCall {
        tool_call: tool_call.clone(),
        tool,
        args,
    })
}

pub(crate) trait ToolUpdateSink: Send {
    /// Send one partial tool result.
    fn send_update(&mut self, update: AgentToolResult) -> BoxFuture<'_, ()>;
}

pub(crate) struct CallbackUpdateSink<F> {
    callback: F,
}

impl<F> CallbackUpdateSink<F> {
    pub(crate) const fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> ToolUpdateSink for CallbackUpdateSink<F>
where
    F: FnMut(AgentToolResult) + Send,
{
    fn send_update(&mut self, update: AgentToolResult) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            (self.callback)(update);
        })
    }
}

pub(crate) async fn execute_prepared_tool_call(
    prepared: &PreparedToolCall,
    signal: &CancellationToken,
    sink: &mut dyn ToolUpdateSink,
) -> ExecutedToolCall {
    let started = Instant::now();
    let run = prepared.tool.execute(ToolCallRequest::new(
        prepared.tool_call.id.clone(),
        prepared.args.clone(),
        signal.clone(),
    ));
    execute_run(prepared, run, started, sink).await
}

pub(crate) async fn execute_run(
    prepared: &PreparedToolCall,
    mut run: crate::tool::ToolRun,
    started: Instant,
    sink: &mut dyn ToolUpdateSink,
) -> ExecutedToolCall {
    while let Some(item) = run.next().await {
        match item {
            ToolRunEvent::Update(result) => sink.send_update(result).await,
            ToolRunEvent::Finished(result) => {
                let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                return match result {
                    Ok(result) => {
                        let is_error = result.is_error == Some(true);
                        ExecutedToolCall {
                            result,
                            is_error,
                            duration_ms,
                        }
                    }
                    Err(error) => ExecutedToolCall {
                        result: create_error_tool_result(error.to_string()),
                        is_error: true,
                        duration_ms,
                    },
                };
            }
        }
    }
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    ExecutedToolCall {
        result: create_error_tool_result(format!(
            "Tool \"{}\" finished without a result",
            prepared.tool_call.name
        )),
        is_error: true,
        duration_ms,
    }
}

pub(crate) async fn finalize_executed_tool_call(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    prepared: PreparedToolCall,
    executed: ExecutedToolCall,
    hooks: &dyn AgentHooks,
    signal: &CancellationToken,
) -> AgentToolCallOutcome {
    let mut result = executed.result;
    let mut is_error = executed.is_error;
    if let Some(after) = hooks
        .after_tool_call(
            AfterToolCallContext {
                assistant_message,
                tool_call: &prepared.tool_call,
                args: &prepared.args,
                result: &result,
                is_error,
                context: current_context,
            },
            signal,
        )
        .await
    {
        // Structured content not replaced along with content may no longer match it.
        let structured_content = after.structured_content.or(if after.content.is_some() {
            None
        } else {
            result.structured_content.clone()
        });
        if let Some(content) = after.content {
            result.content = content;
        }
        if let Some(details) = after.details {
            result.details = Some(details);
        }
        if let Some(usage) = after.usage {
            result.usage = Some(usage);
        }
        if let Some(terminate) = after.terminate {
            result.terminate = Some(terminate);
        }
        result.structured_content = structured_content;
        if let Some(error) = after.is_error {
            is_error = error;
        }
    }
    AgentToolCallOutcome {
        tool_call: prepared.tool_call,
        result,
        is_error,
        duration_ms: Some(executed.duration_ms),
    }
}

pub(crate) const fn finalize_immediate_tool_call(
    tool_call: ToolCall,
    result: AgentToolResult,
    is_error: bool,
) -> AgentToolCallOutcome {
    AgentToolCallOutcome {
        tool_call,
        result,
        is_error,
        duration_ms: None,
    }
}
