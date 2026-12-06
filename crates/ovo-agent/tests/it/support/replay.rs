//! Shared frozen-vector replay support.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use futures::future::BoxFuture;
use ovo_agent::{
    AfterToolCallContext, AfterToolCallResult, Agent, AgentHooks, AgentMessage, AgentTool,
    AgentToolResult, AgentTurnDecision, BeforeToolCallContext, BeforeToolCallResult, QueueMode,
    Spawn, StreamFn, ToolCallRequest, ToolError, ToolRun, ToolRunEvent,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::stream::{AssistantStream, DoneReason, ErrorReason};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use crate::support::faux::{
    FauxModelDefinition, FauxOptions, FauxProvider, FauxResponseStep, FauxTokenSize, faux_provider,
};

fn wall_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as i64)
}

pub(crate) fn first_diff(left: &Value, right: &Value, path: &str) -> Option<String> {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            if a.len() != b.len() {
                return Some(format!(
                    "{path}: object keys actual {:?} expected {:?}",
                    a.keys().collect::<Vec<_>>(),
                    b.keys().collect::<Vec<_>>()
                ));
            }
            for (key, value) in a {
                if let Some(other) = b.get(key) {
                    if let Some(diff) = first_diff(value, other, &format!("{path}.{key}")) {
                        return Some(diff);
                    }
                }
            }
            None
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!(
                    "{path}: array length actual {} expected {}\nactual {}\nexpected {}",
                    a.len(),
                    b.len(),
                    short(a),
                    short(b)
                ));
            }
            for (index, (value, other)) in a.iter().zip(b).enumerate() {
                if let Some(diff) = first_diff(value, other, &format!("{path}[{index}]")) {
                    return Some(diff);
                }
            }
            None
        }
        (Value::Number(a), Value::Number(b)) if a.as_f64() == b.as_f64() => None,
        _ if left == right => None,
        _ => Some(format!(
            "{path}: actual {} expected {}",
            short(left),
            short(right)
        )),
    }
}

fn short(value: &impl serde::Serialize) -> String {
    let text = ovo_ai::json::to_string(value).unwrap_or_default();
    if text.len() > 2000 {
        format!("{}...", &text[..2000])
    } else {
        text
    }
}

pub(crate) fn mask(value: Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.into_iter().map(mask).collect()),
        Value::Object(mut map) => {
            // faux-message-metadata: pi's faux copies scripted usage and
            // errorMessage onto partials from start; ovo-ai sends them only
            // with the terminal event. Mask exactly those fields on assistant
            // partials carried by message events. The same incomplete metadata copy keeps the scripted wall-clock timestamp out of the accumulator, so assistant-message durationMs presence is masked as wall-clock data.
            // toolcall-start-partial: ovo-ai emits toolcall_start before the
            // call id/name reach the partial, so mask exactly those fields in
            // the content block at assistantMessageEvent.contentIndex.
            if matches!(
                map.get("type").and_then(Value::as_str),
                Some("message_start" | "message_update")
            ) && let Some(message) = map.get_mut("message").and_then(Value::as_object_mut)
                && message.get("role").and_then(Value::as_str) == Some("assistant")
                && message.get("stopReason").and_then(Value::as_str) == Some("pending")
            {
                message.insert(String::from("usage"), Value::Null);
                message.insert(String::from("errorMessage"), Value::Null);
            }
            if map.get("type").and_then(Value::as_str) == Some("message_update")
                && map
                    .get("assistantMessageEvent")
                    .and_then(|event| event.get("type"))
                    .and_then(Value::as_str)
                    == Some("toolcall_start")
                && let Some(content_index) = map
                    .get("assistantMessageEvent")
                    .and_then(|event| event.get("contentIndex"))
                    .and_then(Value::as_u64)
                && let Some(block) = map
                    .get_mut("message")
                    .and_then(Value::as_object_mut)
                    .and_then(|message| message.get_mut("content"))
                    .and_then(Value::as_array_mut)
                    .and_then(|content| content.get_mut(content_index as usize))
                && let Some(block) = block.as_object_mut()
            {
                block.insert(String::from("id"), Value::Null);
                block.insert(String::from("name"), Value::Null);
            }
            if map.get("role").and_then(Value::as_str) == Some("assistant") {
                // The scripted wall-clock timestamp never reaches ovo-ai's
                // stream accumulator, so its terminal duration is absent
                // while upstream's is present. Duration values are already
                // wall-clock data; mask presence for assistant messages too.
                map.insert(String::from("durationMs"), Value::Null);
            }
            Value::Object(
                map.into_iter()
                    .map(|(key, child)| {
                        let child = if key == "durationMs" && child.is_number() {
                            json!(0)
                        } else if key == "timestamp"
                            && child
                                .as_i64()
                                .is_some_and(|timestamp| timestamp >= 1_000_000_000_000)
                        {
                            json!(0)
                        } else {
                            mask(child)
                        };
                        (key, child)
                    })
                    .collect(),
            )
        }
        scalar => scalar,
    }
}

pub(crate) fn all_diffs(left: &Value, right: &Value, path: &str, diffs: &mut Vec<String>) {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                if let Some(other) = b.get(key) {
                    all_diffs(value, other, &format!("{path}.{key}"), diffs);
                } else {
                    diffs.push(format!(
                        "{path}.{key}: actual {} expected <missing>",
                        short(value)
                    ));
                }
            }
            for (key, value) in b {
                if !a.contains_key(key) {
                    diffs.push(format!(
                        "{path}.{key}: actual <missing> expected {}",
                        short(value)
                    ));
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                diffs.push(format!(
                    "{path}: array length actual {} expected {}",
                    a.len(),
                    b.len()
                ));
            }
            for (index, (value, other)) in a.iter().zip(b).enumerate() {
                all_diffs(value, other, &format!("{path}[{index}]"), diffs);
            }
        }
        (Value::Number(a), Value::Number(b)) if a.as_f64() == b.as_f64() => {}
        _ if left == right => {}
        _ => diffs.push(format!("{path}: actual {left} expected {right}")),
    }
}

pub(crate) fn snapshot_event(event: &ovo_agent::AgentEvent) -> Value {
    let mut value = serde_json::to_value(event).expect("event serialization");
    if matches!(event, ovo_agent::AgentEvent::MessageUpdate { .. })
        && let Some(object) = value.as_object_mut()
    {
        let message = object.get("message").cloned();
        if let Some(stream_event) = object
            .get_mut("assistantMessageEvent")
            .and_then(Value::as_object_mut)
        {
            let partial = stream_event.get("partial").cloned();
            assert!(
                partial.as_ref() == message.as_ref(),
                "message_update partial must equal message"
            );
            stream_event.remove("partial");
        }
    }
    mask(value)
}

pub(crate) fn parse_messages(value: &Value) -> Vec<AgentMessage> {
    serde_json::from_value(value.clone()).expect("agent messages")
}

pub(crate) fn parse_message(value: &Value) -> AgentMessage {
    serde_json::from_value(value.clone()).expect("agent message")
}

pub(crate) fn queue_mode(value: Option<&Value>) -> QueueMode {
    match value.and_then(Value::as_str) {
        Some("all") => QueueMode::All,
        _ => QueueMode::OneAtATime,
    }
}

pub(crate) struct MessageQueue {
    pub(crate) mode: QueueMode,
    pub(crate) items: Mutex<Vec<AgentMessage>>,
}

impl MessageQueue {
    pub(crate) fn new(mode: QueueMode, initial: Vec<AgentMessage>) -> Self {
        Self {
            mode,
            items: Mutex::new(initial),
        }
    }

    pub(crate) fn push(&self, message: AgentMessage) {
        self.items.lock().expect("queue").push(message);
    }

    pub(crate) fn drain(&self) -> Vec<AgentMessage> {
        let mut items = self.items.lock().expect("queue");
        let count = if self.mode == QueueMode::All {
            items.len()
        } else {
            usize::from(!items.is_empty())
        };
        items.drain(..count).collect()
    }
}

pub(crate) struct Gate {
    open: AtomicBool,
    notify: tokio::sync::Notify,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: AtomicBool::new(false),
            notify: tokio::sync::Notify::new(),
        }
    }
    async fn wait(&self) {
        loop {
            if self.open.load(Ordering::Acquire) {
                return;
            }
            self.notify.notified().await;
        }
    }
    fn open(&self) {
        self.open.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }
}

pub(crate) struct Driver {
    pub(crate) token: CancellationToken,
    pub(crate) steering: Arc<MessageQueue>,
    pub(crate) follow_ups: Arc<MessageQueue>,
    pub(crate) gates: Mutex<HashMap<String, Arc<Gate>>>,
    pub(crate) executed: Mutex<Vec<String>>,
    pub(crate) agent: Mutex<Option<Weak<Agent>>>,
    pub(crate) agent_errors: Mutex<Vec<Value>>,
}

impl Driver {
    pub(crate) fn new(
        token: CancellationToken,
        steering: Arc<MessageQueue>,
        follow_ups: Arc<MessageQueue>,
    ) -> Self {
        Self {
            token,
            steering,
            follow_ups,
            gates: Mutex::new(HashMap::new()),
            executed: Mutex::new(Vec::new()),
            agent: Mutex::new(None),
            agent_errors: Mutex::new(Vec::new()),
        }
    }

    fn gate(&self, name: &str) -> Arc<Gate> {
        self.gates
            .lock()
            .expect("gates")
            .entry(name.to_owned())
            .or_insert_with(|| Arc::new(Gate::new()))
            .clone()
    }

    pub(crate) fn steer(&self, message: AgentMessage) {
        if let Some(agent) = self
            .agent
            .lock()
            .expect("agent")
            .as_ref()
            .and_then(Weak::upgrade)
        {
            agent.steer(message);
        } else {
            self.steering.push(message);
        }
    }

    pub(crate) fn follow_up(&self, message: AgentMessage) {
        if let Some(agent) = self
            .agent
            .lock()
            .expect("agent")
            .as_ref()
            .and_then(Weak::upgrade)
        {
            agent.follow_up(message);
        } else {
            self.follow_ups.push(message);
        }
    }

    pub(crate) fn abort(&self) {
        if let Some(agent) = self
            .agent
            .lock()
            .expect("agent")
            .as_ref()
            .and_then(Weak::upgrade)
        {
            agent.abort();
        } else {
            self.token.cancel();
        }
    }

    pub(crate) async fn agent_call(&self, kind: &str) {
        let result = if let Some(agent) = self
            .agent
            .lock()
            .expect("agent")
            .as_ref()
            .and_then(Weak::upgrade)
        {
            match kind {
                "prompt" => agent
                    .prompt_text("nested", Vec::new())
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
                "continue" => agent
                    .continue_run()
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
                "reset" => agent.reset().map_err(|error| error.to_string()),
                _ => Ok(()),
            }
        } else {
            Ok(())
        };
        let entry = match result {
            Ok(()) => Value::Null,
            Err(error) => json!(error.to_string()),
        };
        self.agent_errors.lock().expect("agent errors").push(entry);
    }
}

pub(crate) struct SpecTool {
    tool: ovo_ai::types::tool::Tool,
    label: String,
    execution_mode: Option<ovo_agent::ToolExecutionMode>,
    prepare_edit_compat: bool,
    steps: HashMap<String, Vec<Value>>,
    driver: Arc<Driver>,
}

impl SpecTool {
    pub(crate) fn new(spec: &Value, driver: Arc<Driver>) -> Arc<dyn AgentTool> {
        let tool = ovo_ai::types::tool::Tool {
            name: spec["name"].as_str().expect("tool name").to_owned(),
            description: spec["description"]
                .as_str()
                .expect("description")
                .to_owned(),
            parameters: spec["parameters"].as_object().expect("parameters").clone(),
            constrained_sampling: None,
        };
        let steps = spec
            .get("steps")
            .and_then(Value::as_object)
            .map(|object| {
                object
                    .iter()
                    .map(|(id, steps)| {
                        (
                            id.clone(),
                            serde_json::from_value(steps.clone()).expect("steps"),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let execution_mode = match spec.get("executionMode").and_then(Value::as_str) {
            Some("sequential") => Some(ovo_agent::ToolExecutionMode::Sequential),
            Some("parallel") => Some(ovo_agent::ToolExecutionMode::Parallel),
            _ => None,
        };
        Arc::new(Self {
            tool,
            label: spec["label"].as_str().expect("label").to_owned(),
            execution_mode,
            prepare_edit_compat: spec.get("prepareArguments").and_then(Value::as_str)
                == Some("editCompat"),
            steps,
            driver,
        })
    }
}

struct ToolScriptState {
    steps: Vec<Value>,
    index: usize,
    finished: bool,
    call: ToolCallRequest,
    driver: Arc<Driver>,
}

impl AgentTool for SpecTool {
    fn tool(&self) -> &ovo_ai::types::tool::Tool {
        &self.tool
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn execution_mode(&self) -> Option<ovo_agent::ToolExecutionMode> {
        self.execution_mode
    }

    fn prepare_arguments(&self, mut arguments: Map<String, Value>) -> Map<String, Value> {
        if self.prepare_edit_compat
            && arguments.get("oldText").is_some_and(Value::is_string)
            && arguments.get("newText").is_some_and(Value::is_string)
        {
            let edit = json!({"oldText": arguments["oldText"].clone(), "newText": arguments["newText"].clone()});
            let mut edits = arguments
                .get("edits")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            edits.push(edit);
            let mut converted = Map::new();
            converted.insert("edits".to_owned(), Value::Array(edits));
            arguments = converted;
        }
        arguments
    }

    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        self.driver
            .executed
            .lock()
            .expect("executed")
            .push(call.tool_call_id.clone());
        let steps = self
            .steps
            .get(&call.tool_call_id)
            .cloned()
            .unwrap_or_else(|| vec![json!({"echoArgs":true})]);
        let state = ToolScriptState {
            steps,
            index: 0,
            finished: false,
            call,
            driver: Arc::clone(&self.driver),
        };
        Box::pin(futures::stream::unfold(state, |mut state| async move {
            loop {
                if state.finished {
                    return None;
                }
                let Some(step) = state.steps.get(state.index).cloned() else {
                    state.finished = true;
                    let message = format!(
                        "tool script for {} ended without a result",
                        state.call.tool_call_id
                    );
                    return Some((ToolRunEvent::Finished(Err(ToolError::new(message))), state));
                };
                state.index += 1;
                if let Some(update) = step.get("update") {
                    let update = serde_json::from_value(update.clone()).expect("tool update");
                    return Some((ToolRunEvent::Update(update), state));
                }
                if let Some(name) = step.get("wait").and_then(Value::as_str) {
                    state.driver.gate(name).wait().await;
                    continue;
                }
                if let Some(name) = step.get("open").and_then(Value::as_str) {
                    state.driver.gate(name).open();
                    continue;
                }
                if let Some(message) = step.get("steer") {
                    state.driver.steer(parse_message(message));
                    continue;
                }
                if let Some(message) = step.get("followUp") {
                    state.driver.follow_up(parse_message(message));
                    continue;
                }
                if step.get("abort") == Some(&Value::Bool(true)) {
                    state.driver.abort();
                    continue;
                }
                if step.get("waitAbort") == Some(&Value::Bool(true)) {
                    state.call.signal.cancelled().await;
                    continue;
                }
                if step.get("echoArgs") == Some(&Value::Bool(true)) {
                    state.finished = true;
                    let text = ovo_ai::json::to_string(&state.call.params).expect("params");
                    let mut result = AgentToolResult::text(text);
                    result.details = Some(state.call.params.clone());
                    return Some((ToolRunEvent::Finished(Ok(result)), state));
                }
                if let Some(value) = step.get("return") {
                    state.finished = true;
                    let result = serde_json::from_value(value.clone()).expect("tool return");
                    return Some((ToolRunEvent::Finished(Ok(result)), state));
                }
                if let Some(message) = step.get("throw").and_then(Value::as_str) {
                    state.finished = true;
                    return Some((ToolRunEvent::Finished(Err(ToolError::new(message))), state));
                }
                if let Some(kind) = step.get("agentCall").and_then(Value::as_str) {
                    state.driver.agent_call(kind).await;
                    continue;
                }
            }
        }))
    }
}

pub(crate) fn zero_usage() -> ovo_ai::types::usage::Usage {
    serde_json::from_value(json!({"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"totalTokens":0,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}})).expect("usage")
}

pub(crate) struct FauxFixture {
    pub(crate) faux: Arc<FauxProvider>,
    pub(crate) stream_fn: Arc<dyn StreamFn>,
}

pub(crate) fn make_stream_fn(
    responses: Vec<Value>,
    driver: Arc<Driver>,
    record: Arc<dyn Fn(Value) + Send + Sync>,
) -> FauxFixture {
    let faux = Arc::new(
        faux_provider(FauxOptions {
            api: Some("faux".to_owned()),
            provider: Some("faux".to_owned()),
            models: vec![
                FauxModelDefinition {
                    id: "faux-1".to_owned(),
                    name: None,
                    reasoning: false,
                    context_window: 128000,
                    max_tokens: 16384,
                },
                FauxModelDefinition {
                    id: "faux-2".to_owned(),
                    name: None,
                    reasoning: true,
                    context_window: 128000,
                    max_tokens: 16384,
                },
            ],
            deferred: None,
            tokens_per_second: Some(1_000_000_000.0),
            token_size: Some(FauxTokenSize {
                min: Some(6),
                max: Some(6),
            }),
        })
        .expect("faux"),
    );
    let responses = Arc::new(responses);
    let call = Arc::new(AtomicUsize::new(0));
    let faux_clone = Arc::clone(&faux);
    let stream_fn = move |model: &Model,
                          context: TranscriptContext,
                          options: SimpleStreamOptions|
          -> AssistantStream {
        record(json!({"request":{
            "model":model.id,
            "messages":mask(serde_json::to_value(context.messages()).expect("messages")),
            "reasoning":options.reasoning.map(|r|serde_json::to_value(r).expect("reasoning")).unwrap_or(Value::Null),
            "apiKey":options.base.api_key.as_ref().map(|k|Value::String(k.expose_secret().to_owned())).unwrap_or(Value::Null),
            "sessionId":options.base.session_id.clone().map(Value::String).unwrap_or(Value::Null),
        }}));
        let index = call.fetch_add(1, Ordering::SeqCst);
        let spec = responses.get(index);
        if let Some(script) = spec.and_then(|spec| spec.get("script")) {
            return script_stream(
                script,
                model,
                options.base.signal.clone(),
                Arc::clone(&driver),
            );
        }
        match spec {
            None => faux_clone.set_responses(Vec::new()),
            Some(spec) if spec.get("faux").is_some() => {
                let message: AssistantMessage =
                    serde_json::from_value(spec["faux"].clone()).expect("faux response");
                faux_clone.set_responses(vec![FauxResponseStep::Factory(Box::new(
                    move |_, _, _, _| {
                        let mut message = message.clone();
                        if message.timestamp == 0 {
                            message.timestamp = wall_ms();
                        }
                        Box::pin(async move { Ok(message) })
                    },
                ))]);
            }
            Some(spec) if spec.get("fauxThrow").is_some() => {
                let message = spec["fauxThrow"].as_str().expect("throw").to_owned();
                faux_clone.set_responses(vec![FauxResponseStep::Factory(Box::new(
                    move |_, _, _, _| {
                        let message = message.clone();
                        Box::pin(async move { Err(message) })
                    },
                ))]);
            }
            Some(spec) if spec.get("fauxAbortThen").is_some() => {
                let message: AssistantMessage =
                    serde_json::from_value(spec["fauxAbortThen"].clone()).expect("abort response");
                let driver = Arc::clone(&driver);
                faux_clone.set_responses(vec![FauxResponseStep::Factory(Box::new(
                    move |_, _, _, _| {
                        let message = message.clone();
                        let driver = Arc::clone(&driver);
                        Box::pin(async move {
                            driver.abort();
                            let mut message = message;
                            if message.timestamp == 0 {
                                message.timestamp = wall_ms();
                            }
                            Ok(message)
                        })
                    },
                ))]);
            }
            Some(_) => faux_clone.set_responses(Vec::new()),
        }
        faux_clone.provider.stream_simple(model, context, options)
    };
    FauxFixture {
        faux,
        stream_fn: Arc::new(stream_fn),
    }
}

fn script_stream(
    spec: &Value,
    model: &Model,
    signal: Option<CancellationToken>,
    driver: Arc<Driver>,
) -> AssistantStream {
    let mut base_value = json!({
        "role":"assistant","content":[],"api":model.api.as_str(),"provider":model.provider.as_str(),"model":model.id,
        "usage":serde_json::to_value(zero_usage()).expect("usage"),"stopReason":"pending","timestamp":0
    });
    base_value["timestamp"] = spec["timestamp"].clone();
    let base: AssistantMessage = serde_json::from_value(base_value).expect("script base");
    let (mut sender, stream) = AssistantStream::channel(base, 32);
    let ops = spec["ops"].as_array().expect("script ops").clone();
    tokio::spawn(async move {
        let mut open_text: Option<usize> = None;
        let mut text = String::new();
        for op in ops {
            match op["op"].as_str().expect("op") {
                "start" => {
                    let _ = sender.start().await;
                }
                "text_start" => {
                    if let Ok(index) = sender.text_start().await {
                        open_text = Some(index);
                        text.clear();
                    }
                }
                "text_delta" => {
                    let index = open_text.unwrap_or(0);
                    let delta = op["delta"].as_str().expect("delta");
                    text.push_str(delta);
                    let _ = sender.text_delta(index, delta).await;
                }
                "text_end" => {
                    let index = open_text.unwrap_or(0);
                    let block = ovo_ai::types::content::TextContent {
                        text: text.clone(),
                        text_signature: None,
                    };
                    let _ = sender.text_end(index, block).await;
                    open_text = None;
                }
                "abort" => driver.abort(),
                "steer" => driver.steer(parse_message(&op["message"])),
                "waitAbort" => {
                    if let Some(signal) = &signal {
                        signal.cancelled().await;
                    }
                }
                "done" => {
                    let reason = serde_json::from_value::<DoneReason>(Value::String(
                        op["reason"].as_str().expect("reason").to_owned(),
                    ))
                    .expect("done reason");
                    let _ = sender.done(reason).await;
                    return;
                }
                "error" => {
                    let reason = serde_json::from_value::<ErrorReason>(Value::String(
                        op["reason"].as_str().expect("reason").to_owned(),
                    ))
                    .expect("error reason");
                    let _ = sender
                        .error(
                            reason,
                            op["errorMessage"]
                                .as_str()
                                .expect("error message")
                                .to_owned(),
                        )
                        .await;
                    return;
                }
                _ => {}
            }
        }
    });
    stream
}

use secrecy::ExposeSecret;

pub(crate) struct VectorHooks {
    spec: Value,
    driver: Arc<Driver>,
    models: Arc<dyn Fn(&str) -> Model + Send + Sync>,
    record: Arc<dyn Fn(Value) + Send + Sync>,
    counters: Mutex<HashMap<&'static str, usize>>,
    pub(crate) serve_queues: bool,
}

impl VectorHooks {
    pub(crate) fn new(
        spec: Value,
        driver: Arc<Driver>,
        models: Arc<dyn Fn(&str) -> Model + Send + Sync>,
        record: Arc<dyn Fn(Value) + Send + Sync>,
    ) -> Self {
        Self {
            spec,
            driver,
            models,
            record,
            counters: Mutex::new(HashMap::new()),
            serve_queues: false,
        }
    }

    fn count(&self, key: &'static str) -> usize {
        let mut counters = self.counters.lock().expect("counters");
        let value = counters.get(key).copied().unwrap_or(0);
        counters.insert(key, value + 1);
        value
    }

    fn convert(&self, messages: &[AgentMessage]) -> Vec<Message> {
        if self.spec.get("convertToLlm").and_then(Value::as_str) == Some("custom-to-user") {
            messages.iter().flat_map(|message| {
                if message.role() == "notification" { Vec::new() }
                else if message.role() == "custom" {
                    let raw = serde_json::to_value(message).expect("custom");
                    vec![serde_json::from_value(json!({"role":"user","content":raw.get("text").cloned().unwrap_or(Value::String(String::new())),"timestamp":raw.get("timestamp").cloned().unwrap_or_else(|| json!(0))})).expect("custom user")]
                } else { message.to_llm().into_iter().collect() }
            }).collect()
        } else {
            messages.iter().filter_map(AgentMessage::to_llm).collect()
        }
    }
}

fn roles(messages: &[AgentMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| json!(message.role()))
        .collect()
}
fn llm_roles(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            json!(match message {
                Message::System(_) => "system",
                Message::User(_) => "user",
                Message::Assistant(_) => "assistant",
                Message::ToolResult(_) => "toolResult",
                _ => "unknown",
            })
        })
        .collect()
}

impl AgentHooks for VectorHooks {
    fn convert_to_llm<'a>(&'a self, messages: &'a [AgentMessage]) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move {
            let out = self.convert(messages);
            (self.record)(
                json!({"hook":"convertToLlm","roles":roles(messages),"out":llm_roles(&out)}),
            );
            out
        })
    }

    fn transform_context<'a>(
        &'a self,
        messages: &'a [AgentMessage],
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<Vec<AgentMessage>>> {
        Box::pin(async move {
            let keep = self
                .spec
                .get("transformContext")
                .and_then(|v| v.get("keepLast"))
                .and_then(Value::as_u64);
            keep.map(|keep| {
                let keep = keep as usize;
                let start = messages.len().saturating_sub(keep);
                let out = messages[start..].to_vec();
                (self.record)(
                    json!({"hook":"transformContext","roles":roles(messages),"out":roles(&out)}),
                );
                out
            })
        })
    }

    fn get_api_key<'a>(&'a self, provider: &'a str) -> BoxFuture<'a, Option<String>> {
        Box::pin(async move {
            self.spec
                .get("getApiKey")
                .and_then(Value::as_str)
                .map(|key| {
                    (self.record)(json!({"hook":"getApiKey","provider":provider}));
                    key.to_owned()
                })
        })
    }

    fn get_steering_messages(&self) -> BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async move {
            if !self.serve_queues {
                return Vec::new();
            }
            let out = self.driver.steering.drain();
            (self.record)(json!({"hook":"getSteeringMessages","count":out.len()}));
            out
        })
    }

    fn get_follow_up_messages(&self) -> BoxFuture<'_, Vec<AgentMessage>> {
        Box::pin(async move {
            if !self.serve_queues {
                return Vec::new();
            }
            let out = self.driver.follow_ups.drain();
            (self.record)(json!({"hook":"getFollowUpMessages","count":out.len()}));
            out
        })
    }

    fn before_tool_call<'a>(
        &'a self,
        ctx: BeforeToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<BeforeToolCallResult>> {
        Box::pin(async move {
            if self.spec.get("beforeToolCall").is_none() {
                return None;
            }
            (self.record)(
                json!({"hook":"beforeToolCall","toolCallId":ctx.tool_call.id,"args":mask(ctx.args.clone()),"contextRoles":roles(&ctx.context.messages)}),
            );
            let spec = self
                .spec
                .get("beforeToolCall")
                .and_then(|all| all.get(&ctx.tool_call.id))
                .cloned();
            let Some(spec) = spec else {
                return None;
            };
            if let Some(set) = spec.get("setArgs").and_then(Value::as_object)
                && let Some(args) = ctx.args.as_object_mut()
            {
                for (key, value) in set {
                    args.insert(key.clone(), value.clone());
                }
            }
            if spec.get("abort") == Some(&Value::Bool(true)) {
                self.driver.abort();
            }
            let blocked = spec.get("block").and_then(Value::as_bool).unwrap_or(false);
            let terminate = spec
                .get("terminate")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let reason = spec
                .get("reason")
                .and_then(Value::as_str)
                .map(str::to_owned);
            if blocked || terminate || reason.is_some() {
                {
                    let mut result = BeforeToolCallResult::new();
                    result.block = blocked;
                    result.reason = reason;
                    result.terminate = terminate;
                    Some(result)
                }
            } else {
                None
            }
        })
    }

    fn after_tool_call<'a>(
        &'a self,
        ctx: AfterToolCallContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AfterToolCallResult>> {
        Box::pin(async move {
            if self.spec.get("afterToolCall").is_none() {
                return None;
            }
            (self.record)(
                json!({"hook":"afterToolCall","toolCallId":ctx.tool_call.id,"isError":ctx.is_error,"result":mask(serde_json::to_value(ctx.result).expect("result"))}),
            );
            let spec = self
                .spec
                .get("afterToolCall")
                .and_then(|all| all.get(&ctx.tool_call.id))
                .cloned();
            spec.and_then(|spec| serde_json::from_value::<AfterToolCallResult>(spec).ok())
        })
    }

    fn finish_turn<'a>(
        &'a self,
        turn: ovo_agent::AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<AgentTurnDecision>> {
        Box::pin(async move {
            let Some(plan) = self.spec.get("finishTurn").and_then(Value::as_array) else {
                return None;
            };
            let index = self.count("finishTurn");
            let decision = plan.get(index).cloned().unwrap_or(Value::Null);
            (self.record)(
                json!({"hook":"finishTurn","stopReason":turn.message.stop_reason,"toolResultIds":turn.tool_results.iter().map(|r|json!(r.tool_call_id)).collect::<Vec<_>>(),"contextRoles":roles(&turn.context.messages),"newMessages":roles(turn.new_messages),"decision":decision}),
            );
            decision.as_str().and_then(|decision| match decision {
                "continue" => Some(AgentTurnDecision::Continue),
                "end" => Some(AgentTurnDecision::End),
                _ => None,
            })
        })
    }

    fn prepare_request<'a>(
        &'a self,
        request: ovo_agent::PrepareRequestContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::AgentRequestUpdate>> {
        Box::pin(async move {
            let Some(plan) = self.spec.get("prepareRequest").and_then(Value::as_array) else {
                return None;
            };
            let index = self.count("prepareRequest");
            let spec = plan.get(index).cloned().unwrap_or(Value::Null);
            (self.record)(
                json!({"hook":"prepareRequest","model":request.model.id,"thinkingLevel":request.thinking_level,"contextRoles":roles(&request.context.messages)}),
            );
            if spec.is_null() {
                return None;
            }
            if let Some(message) = spec.get("steer") {
                self.driver.steer(parse_message(message));
            }
            {
                let mut update = ovo_agent::AgentRequestUpdate::new();
                update.context = spec.get("messages").map(|messages| {
                    ovo_agent::AgentContext::new(
                        parse_messages(messages),
                        request.context.tools.clone(),
                    )
                });
                update.model = spec
                    .get("model")
                    .and_then(Value::as_str)
                    .map(|id| (self.models)(id));
                update.thinking_level =
                    spec.get("thinkingLevel")
                        .and_then(Value::as_str)
                        .map(|level| {
                            serde_json::from_value::<ModelThinkingLevel>(json!(level))
                                .expect("thinking")
                        });
                Some(update)
            }
        })
    }

    fn prepare_next_turn<'a>(
        &'a self,
        turn: ovo_agent::AgentTurnContext<'a>,
        _signal: &'a CancellationToken,
    ) -> BoxFuture<'a, Option<ovo_agent::AgentLoopTurnUpdate>> {
        Box::pin(async move {
            let Some(plan) = self.spec.get("prepareNextTurn").and_then(Value::as_array) else {
                return None;
            };
            let index = self.count("prepareNextTurn");
            let spec = plan.get(index).cloned().unwrap_or(Value::Null);
            (self.record)(
                json!({"hook":"prepareNextTurn","toolResultIds":turn.tool_results.iter().map(|r|json!(r.tool_call_id)).collect::<Vec<_>>(),"contextRoles":roles(&turn.context.messages)}),
            );
            if spec.is_null() {
                return None;
            }
            if let Some(message) = spec.get("steer") {
                self.driver.steer(parse_message(message));
            }
            if spec.get("abort") == Some(&Value::Bool(true)) {
                self.driver.abort();
            }
            {
                let mut update = ovo_agent::AgentLoopTurnUpdate::new();
                update.context = spec.get("replaceMessages").map(|messages| {
                    ovo_agent::AgentContext::new(
                        parse_messages(messages),
                        turn.context.tools.clone(),
                    )
                });
                update.messages = spec.get("messages").map(parse_messages).unwrap_or_default();
                update.model = spec
                    .get("model")
                    .and_then(Value::as_str)
                    .map(|id| (self.models)(id));
                update.thinking_level =
                    spec.get("thinkingLevel")
                        .and_then(Value::as_str)
                        .map(|level| {
                            serde_json::from_value::<ModelThinkingLevel>(json!(level))
                                .expect("thinking")
                        });
                Some(update)
            }
        })
    }
}

pub(crate) struct TokioSpawn;
impl Spawn for TokioSpawn {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        tokio::spawn(task);
    }
}
