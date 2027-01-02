//! Bounded nested tool execution (`ExtensionToolContext::execute_tool`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use futures::future::BoxFuture;
use ovo_agent::{
    AgentContext, AgentHooks, AgentToolCallOutcome, AgentToolResult, BeforeToolCallContext,
    BeforeToolCallResult, RunToolCallOptions, ToolExecutionMode,
};
use ovo_ai::json;
use ovo_ai::types::content::{StopReason, ToolCall, UserContentBlock};
use ovo_ai::types::message::{
    AssistantMessage, NestedToolCallRecord, NestedToolCallStatus, NestedToolCalls,
};
use ovo_ai::types::tool::Tool;
use ovo_ai::types::usage::Usage;
use ovo_ext::{
    ExecuteToolOptions, ExtensionError, NestedToolHost, ToolCallDecision, ToolCallEvent,
    ToolResultEvent,
};
use serde_json::{Map, Value};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use super::{AgentSession, SessionEvent};
use crate::compaction::summary::combine_usage;

/// Hard bounds matching upstream `NESTED_CALL_LIMITS`.
pub(crate) const MAX_NESTED_CALLS: usize = 256;
/// Maximum serialized UTF-8 argument bytes stored for a single nested call.
pub(crate) const MAX_ARG_BYTES_PER_CALL: usize = 8 * 1024;
/// Maximum combined serialized UTF-8 argument bytes across one root call.
pub(crate) const MAX_ARG_BYTES_TOTAL: usize = 32 * 1024;
/// Maximum UTF-16 code units kept for a nested call error string.
pub(crate) const MAX_ERROR_UTF16_UNITS: usize = 500;

fn truncate_utf16(text: &str, max_units: usize) -> String {
    let mut used = 0usize;
    let mut end = 0usize;
    for ch in text.chars() {
        let len = ch.len_utf16();
        if used + len > max_units {
            break;
        }
        used += len;
        end += ch.len_utf8();
    }
    text.get(..end).unwrap_or(text).to_owned()
}

fn text_of(result: &AgentToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|block| match block {
            UserContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Bounded collector for all nested calls made during one root tool call.
#[derive(Default)]
pub(crate) struct NestedCallRecorder {
    calls: Vec<NestedToolCallRecord>,
    started_at: Vec<Option<Instant>>,
    complete: bool,
    initialized: bool,
    argument_bytes: usize,
    usage: Option<Usage>,
}

impl NestedCallRecorder {
    const fn new() -> Self {
        Self {
            calls: Vec::new(),
            started_at: Vec::new(),
            complete: true,
            initialized: true,
            argument_bytes: 0,
            usage: None,
        }
    }

    fn start(&mut self, call: &ToolCall) -> Option<usize> {
        if !self.initialized {
            *self = Self::new();
        }
        if self.calls.len() >= MAX_NESTED_CALLS {
            self.complete = false;
            return None;
        }
        let encoded = json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
        let bytes = encoded.len();
        let (arguments, arguments_bytes) = if bytes > MAX_ARG_BYTES_PER_CALL
            || self.argument_bytes.saturating_add(bytes) > MAX_ARG_BYTES_TOTAL
        {
            self.complete = false;
            (None, Some(u64::try_from(bytes).unwrap_or(u64::MAX)))
        } else {
            self.argument_bytes += bytes;
            let parsed = json::from_str::<Map<String, Value>>(&encoded).ok();
            (parsed, None)
        };
        let index = self.calls.len();
        self.calls.push(NestedToolCallRecord {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments,
            arguments_bytes,
            status: NestedToolCallStatus::Unfinished,
            duration_ms: None,
            error: None,
        });
        self.started_at.push(Some(Instant::now()));
        Some(index)
    }

    fn finish(&mut self, index: Option<usize>, is_error: bool, error_text: &str) {
        let Some(index) = index else {
            return;
        };
        let elapsed = self
            .started_at
            .get_mut(index)
            .and_then(Option::take)
            .map(|started| u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        if let Some(record) = self.calls.get_mut(index) {
            record.status = if is_error {
                NestedToolCallStatus::Error
            } else {
                NestedToolCallStatus::Ok
            };
            record.duration_ms = elapsed;
            if is_error && !error_text.is_empty() {
                record.error = Some(truncate_utf16(error_text, MAX_ERROR_UTF16_UNITS));
            }
        }
    }

    fn add_usage(&mut self, usage: Usage) {
        self.usage = Some(
            self.usage
                .map_or(usage, |prev| combine_usage(&prev, &usage)),
        );
    }

    fn snapshot(&self) -> (Option<NestedToolCalls>, Option<Usage>) {
        if self.calls.is_empty() && self.complete {
            return (None, self.usage);
        }
        let all_finished = self
            .calls
            .iter()
            .all(|call| call.status != NestedToolCallStatus::Unfinished);
        (
            Some(NestedToolCalls {
                calls: self.calls.clone(),
                complete: self.complete && all_finished,
            }),
            self.usage,
        )
    }
}

struct Scope {
    recorder: Arc<Mutex<NestedCallRecorder>>,
    next_id: usize,
    holds_queue: bool,
    is_child: bool,
}

/// Runs nested tool calls with FIFO exclusive queueing and bounded recording.
pub(crate) struct NestedToolCallRunner {
    scopes: Mutex<BTreeMap<String, Scope>>,
    queue: Arc<Semaphore>,
}

impl Default for NestedToolCallRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl NestedToolCallRunner {
    pub(crate) fn new() -> Self {
        Self {
            scopes: Mutex::new(BTreeMap::new()),
            // Tokio's semaphore is strictly FIFO; dropping OwnedSemaphorePermit
            // releases the queue even if the holder future is cancelled.
            queue: Arc::new(Semaphore::new(1)),
        }
    }

    fn begin_child(
        &self,
        caller_id: &str,
        name: &str,
        args: Value,
    ) -> (
        ToolCall,
        Arc<Mutex<NestedCallRecorder>>,
        bool,
        Option<usize>,
    ) {
        let mut scopes = self
            .scopes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let scope = scopes.entry(caller_id.to_owned()).or_insert_with(|| Scope {
            recorder: Arc::new(Mutex::new(NestedCallRecorder::new())),
            next_id: 1,
            holds_queue: false,
            is_child: false,
        });
        let id = format!("{caller_id}/{}", scope.next_id);
        scope.next_id += 1;
        let recorder = Arc::clone(&scope.recorder);
        let holds_queue = scope.holds_queue;
        drop(scopes);
        let arguments = match args {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        let tool_call = ToolCall {
            id,
            name: name.to_owned(),
            arguments,
            thought_signature: None,
            namespace: None,
            arguments_error: None,
        };
        let record_idx = recorder
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .start(&tool_call);
        (tool_call, recorder, holds_queue, record_idx)
    }

    fn register_child_scope(
        &self,
        child_id: String,
        recorder: Arc<Mutex<NestedCallRecorder>>,
        holds_queue: bool,
    ) {
        self.scopes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                child_id,
                Scope {
                    recorder,
                    next_id: 1,
                    holds_queue,
                    is_child: true,
                },
            );
    }

    fn remove_scope(&self, id: &str) -> Option<Scope> {
        self.scopes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(id)
    }

    pub(super) fn remove_root_scope(&self, root_id: &str) {
        let mut scopes = self
            .scopes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if scopes.get(root_id).is_some_and(|scope| !scope.is_child) {
            scopes.remove(root_id);
        }
    }

    /// Take the recorded nested calls and summed usage for one root call,
    /// merging them into `result` exactly once. Nested child calls share their
    /// root's recorder and are skipped here so usage is never double-counted.
    pub(crate) fn apply_to_result(&self, root_id: &str, result: &mut AgentToolResult) {
        let scope = {
            let mut scopes = self
                .scopes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if scopes.get(root_id).is_none_or(|scope| scope.is_child) {
                return;
            }
            scopes.remove(root_id)
        };
        let Some(scope) = scope else {
            return;
        };
        let (nested_calls, nested_usage) = scope
            .recorder
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot();
        if let Some(record) = nested_calls {
            result.nested_calls = Some(record);
        }
        if let Some(nested_usage) = nested_usage {
            result.usage = Some(
                result
                    .usage
                    .map_or(nested_usage, |own| combine_usage(&own, &nested_usage)),
            );
        }
    }
}

struct ScopeRemovalGuard<'a> {
    runner: &'a NestedToolCallRunner,
    child_id: String,
}

impl Drop for ScopeRemovalGuard<'_> {
    fn drop(&mut self) {
        drop(self.runner.remove_scope(&self.child_id));
    }
}

struct NestedHooks {
    extensions: Arc<ovo_ext::Runner>,
    parent_tool_call_id: String,
}

impl AgentHooks for NestedHooks {
    fn before_tool_call<'a>(
        &'a self,
        ctx: BeforeToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<BeforeToolCallResult>> {
        Box::pin(async move {
            let event = ToolCallEvent {
                tool_name: ctx.tool_call.name.clone(),
                tool_call_id: ctx.tool_call.id.clone(),
                parent_tool_call_id: Some(self.parent_tool_call_id.clone()),
                input: ctx.args.clone(),
            };
            match self.extensions.before_tool_call(event).await {
                Ok(ToolCallDecision::Allow) => None,
                Ok(ToolCallDecision::Mutate(next)) => {
                    *ctx.args = next;
                    None
                }
                Ok(ToolCallDecision::Block { reason, terminate }) => {
                    let mut result = BeforeToolCallResult::new();
                    result.block = true;
                    result.reason = reason;
                    result.terminate = terminate;
                    Some(result)
                }
                Err(error) => {
                    let mut result = BeforeToolCallResult::new();
                    result.block = true;
                    result.reason = Some(format!("Extension failed, blocking execution: {error}"));
                    Some(result)
                }
            }
        })
    }

    fn after_tool_call<'a>(
        &'a self,
        ctx: ovo_agent::AfterToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::AfterToolCallResult>> {
        Box::pin(async move {
            let event = ToolResultEvent {
                tool_call_id: ctx.tool_call.id.clone(),
                parent_tool_call_id: Some(self.parent_tool_call_id.clone()),
                tool_name: ctx.tool_call.name.clone(),
                input: ctx.args.clone(),
                content: ctx.result.content.clone(),
                details: ctx.result.details.clone(),
                structured_content: ctx.result.structured_content.clone(),
                is_error: ctx.is_error,
                usage: ctx.result.usage,
                terminate: ctx.result.terminate,
            };
            let edit = self.extensions.after_tool_call(event).await?;
            let mut result = ovo_agent::AfterToolCallResult::new();
            result.content = edit.content;
            result.details = edit.details;
            result.structured_content = edit.structured_content;
            result.is_error = edit.is_error;
            result.usage = edit.usage;
            result.terminate = edit.terminate;
            Some(result)
        })
    }
}

pub(super) struct SessionNestedHost {
    session: Weak<AgentSession>,
    runner: Arc<NestedToolCallRunner>,
}

impl SessionNestedHost {
    pub(super) fn from_slot(
        slot: &Arc<OnceLock<Weak<AgentSession>>>,
        runner: Arc<NestedToolCallRunner>,
    ) -> Self {
        Self {
            session: slot.get().cloned().unwrap_or_default(),
            runner,
        }
    }
}

impl NestedToolHost for SessionNestedHost {
    fn tools(&self) -> Vec<Tool> {
        let Some(session) = self.session.upgrade() else {
            return Vec::new();
        };
        session
            .callable_tools()
            .into_iter()
            .map(|tool| tool.tool().clone())
            .collect()
    }

    fn execute_tool(
        &self,
        caller_id: String,
        parent_signal: CancellationToken,
        name: String,
        args: Value,
        options: ExecuteToolOptions,
    ) -> BoxFuture<'_, Result<AgentToolCallOutcome, ExtensionError>> {
        Box::pin(async move {
            let session = self.session.upgrade().ok_or(ExtensionError::StaleContext)?;
            session.context_gate().check()?;
            let callable = session.callable_tools();
            let (tool_call, recorder, holds_queue, record_idx) =
                self.runner.begin_child(&caller_id, &name, args);
            emit_nested_start(&session, &caller_id, &tool_call);

            let child_signal = parent_signal.child_token();
            let explicit_signal = options.signal;
            let exclusive = !holds_queue && is_sequential_tool(&callable, &name);
            let Ok(permit) = self
                .acquire_nested_permit(exclusive, &child_signal, explicit_signal.as_ref())
                .await
            else {
                abort_nested_wait(&session, &recorder, record_idx, &caller_id, &tool_call);
                return Err(ExtensionError::Cancelled);
            };
            self.runner.register_child_scope(
                tool_call.id.clone(),
                Arc::clone(&recorder),
                holds_queue || exclusive,
            );
            let _guard = ScopeRemovalGuard {
                runner: &self.runner,
                child_id: tool_call.id.clone(),
            };
            let outcome = run_nested_call(
                &session,
                &callable,
                &caller_id,
                &tool_call,
                &child_signal,
                explicit_signal.as_ref(),
                options.on_update,
            )
            .await;
            finish_nested_call(
                &session, &recorder, record_idx, &caller_id, &tool_call, &outcome,
            );
            drop(permit);
            Ok(outcome)
        })
    }
}

impl SessionNestedHost {
    async fn acquire_nested_permit(
        &self,
        exclusive: bool,
        child_signal: &CancellationToken,
        explicit_signal: Option<&CancellationToken>,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>, ()> {
        if !exclusive {
            return Ok(None);
        }
        let acquire = Arc::clone(&self.runner.queue).acquire_owned();
        if let Some(opt_signal) = explicit_signal {
            tokio::select! {
                biased;
                () = child_signal.cancelled() => Err(()),
                () = opt_signal.cancelled() => {
                    child_signal.cancel();
                    Err(())
                }
                permit = acquire => permit.map(Some).map_err(|_| ()),
            }
        } else {
            tokio::select! {
                biased;
                () = child_signal.cancelled() => Err(()),
                permit = acquire => permit.map(Some).map_err(|_| ()),
            }
        }
    }
}

fn is_sequential_tool(tools: &[Arc<dyn ovo_agent::AgentTool>], name: &str) -> bool {
    tools
        .iter()
        .find(|tool| tool.tool().name == name)
        .and_then(|tool| tool.execution_mode())
        == Some(ToolExecutionMode::Sequential)
}

fn emit_nested_start(session: &AgentSession, caller_id: &str, tool_call: &ToolCall) {
    session.shared.emit(&SessionEvent::ToolExecutionStart {
        tool_call_id: tool_call.id.clone(),
        tool_name: tool_call.name.clone(),
        args: Value::Object(tool_call.arguments.clone()),
        parent_tool_call_id: Some(caller_id.to_owned()),
    });
}

fn abort_nested_wait(
    session: &AgentSession,
    recorder: &Arc<Mutex<NestedCallRecorder>>,
    record_idx: Option<usize>,
    caller_id: &str,
    tool_call: &ToolCall,
) {
    recorder
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .finish(record_idx, true, "Operation aborted");
    session.shared.emit(&SessionEvent::ToolExecutionEnd {
        tool_call_id: tool_call.id.clone(),
        tool_name: tool_call.name.clone(),
        result: AgentToolResult::text("Operation aborted"),
        is_error: true,
        duration_ms: None,
        parent_tool_call_id: Some(caller_id.to_owned()),
    });
}

fn empty_assistant() -> AssistantMessage {
    AssistantMessage {
        content: Vec::new(),
        api: String::new().into(),
        provider: String::new().into(),
        model: String::new(),
        usage: Usage::default(),
        stop_reason: StopReason::ToolUse,
        provider_thinking_level: None,
        response_id: None,
        response_model: None,
        raw_stop_reason: None,
        error_message: None,
        error_classification: None,
        diagnostics: None,
        deferred: None,
        end_turn: None,
        timestamp: 0,
        duration_ms: None,
        thinking_level: None,
    }
}

async fn run_nested_call(
    session: &AgentSession,
    callable: &[Arc<dyn ovo_agent::AgentTool>],
    caller_id: &str,
    tool_call: &ToolCall,
    child_signal: &CancellationToken,
    explicit_signal: Option<&CancellationToken>,
    user_update: Option<ovo_ext::ToolUpdateCallback>,
) -> AgentToolCallOutcome {
    let assistant = empty_assistant();
    let context = AgentContext::new(Vec::new(), callable.to_vec());
    let hooks = NestedHooks {
        extensions: session.extensions(),
        parent_tool_call_id: caller_id.to_owned(),
    };
    let shared_for_update = Arc::clone(&session.shared);
    let update_id = tool_call.id.clone();
    let update_name = tool_call.name.clone();
    let update_args = Value::Object(tool_call.arguments.clone());
    let update_parent = caller_id.to_owned();
    let on_update = move |partial: &AgentToolResult| {
        if let Some(callback) = &user_update {
            callback(partial);
        }
        shared_for_update.emit(&SessionEvent::ToolExecutionUpdate {
            tool_call_id: update_id.clone(),
            tool_name: update_name.clone(),
            args: update_args.clone(),
            partial_result: partial.clone(),
            parent_tool_call_id: Some(update_parent.clone()),
        });
    };
    let mut run_opts =
        RunToolCallOptions::new(callable, &assistant, &context, &hooks, child_signal.clone());
    run_opts.on_update = Some(&on_update);
    let call_future = ovo_agent::run_tool_call(tool_call, run_opts);
    let Some(opt_signal) = explicit_signal else {
        return call_future.await;
    };
    tokio::pin!(call_future);
    tokio::select! {
        biased;
        outcome = &mut call_future => outcome,
        () = opt_signal.cancelled() => {
            child_signal.cancel();
            call_future.await
        }
    }
}

fn finish_nested_call(
    session: &AgentSession,
    recorder: &Arc<Mutex<NestedCallRecorder>>,
    record_idx: Option<usize>,
    caller_id: &str,
    tool_call: &ToolCall,
    outcome: &AgentToolCallOutcome,
) {
    let error_text = text_of(&outcome.result);
    {
        let mut rec = recorder
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        rec.finish(record_idx, outcome.is_error, &error_text);
        if let Some(usage) = outcome.result.usage {
            rec.add_usage(usage);
        }
    }
    session.shared.emit(&SessionEvent::ToolExecutionEnd {
        tool_call_id: tool_call.id.clone(),
        tool_name: tool_call.name.clone(),
        result: outcome.result.clone(),
        is_error: outcome.is_error,
        duration_ms: outcome.duration_ms,
        parent_tool_call_id: Some(caller_id.to_owned()),
    });
}
