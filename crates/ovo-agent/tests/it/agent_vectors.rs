//! Frozen agent-state vector replay.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use ovo_agent::{Agent, AgentInitialState, AgentOptions, QueueMode};
use proptest as _;
use serde_json::{Value, json};
use thiserror as _;
use tokio_util::sync::CancellationToken;
use tracing as _;

// Re-exported helper struct is local to support; use its TokioSpawn directly.
use crate::support::TokioSpawn;
use crate::support::*;

fn snapshot_state(agent: &Agent) -> Value {
    let state = agent.state();
    mask(json!({
        "systemPrompt": state.system_prompt,
        "model": state.model.id,
        "thinkingLevel": state.thinking_level,
        "tools": state.tools.iter().map(|tool| tool.tool().name.clone()).collect::<Vec<_>>(),
        "messages": serde_json::to_value(&state.messages).expect("messages"),
        "isStreaming": state.is_streaming,
        "streamingMessage": state.streaming_message.map(|message| serde_json::to_value(message).expect("streaming")).unwrap_or(Value::Null),
        "pendingToolCalls": state.pending_tool_calls,
        "errorMessage": state.error_message.map(Value::String).unwrap_or(Value::Null),
        "queued": serde_json::to_value(agent.peek_queued_messages()).expect("queued"),
        "hasQueuedMessages": agent.has_queued_messages(),
        "steeringMode": agent.steering_mode(),
        "followUpMode": agent.follow_up_mode(),
    }))
}

async fn run_agent_case(case: &Value) -> Value {
    let input = &case["input"];
    let events = Arc::new(Mutex::new(Vec::<Value>::new()));
    let requests = Arc::new(Mutex::new(Vec::<Value>::new()));
    let hook_calls = Arc::new(Mutex::new(Vec::<Value>::new()));
    let request_record = {
        let requests = Arc::clone(&requests);
        Arc::new(move |entry: Value| requests.lock().expect("requests").push(entry))
            as Arc<dyn Fn(Value) + Send + Sync>
    };
    let hook_record = {
        let hook_calls = Arc::clone(&hook_calls);
        Arc::new(move |entry: Value| hook_calls.lock().expect("hooks").push(entry))
            as Arc<dyn Fn(Value) + Send + Sync>
    };
    let steering = Arc::new(MessageQueue::new(QueueMode::OneAtATime, Vec::new()));
    let follow_ups = Arc::new(MessageQueue::new(QueueMode::OneAtATime, Vec::new()));
    let driver = Arc::new(Driver::new(CancellationToken::new(), steering, follow_ups));
    let fixture = make_stream_fn(
        input["responses"].as_array().expect("responses").clone(),
        Arc::clone(&driver),
        request_record,
    );
    let models = fixture.faux.models().to_vec();
    let model_for = Arc::new(move |id: &str| {
        models
            .iter()
            .find(|model| model.id == id)
            .cloned()
            .expect("faux model")
    }) as Arc<dyn Fn(&str) -> ovo_ai::types::model::Model + Send + Sync>;
    let hooks = VectorHooks::new(
        input.get("hooks").cloned().unwrap_or_else(|| json!({})),
        Arc::clone(&driver),
        model_for.clone(),
        hook_record,
    );

    let mut by_name = HashMap::new();
    for spec in input["tools"].as_array().expect("tools") {
        by_name.insert(
            spec["name"].as_str().expect("name").to_owned(),
            SpecTool::new(spec, Arc::clone(&driver)),
        );
    }
    let pick = |names: &Value| {
        names
            .as_array()
            .expect("tool names")
            .iter()
            .map(|name| by_name[name.as_str().expect("name")].clone())
            .collect::<Vec<_>>()
    };

    let mut initial = AgentInitialState::new();
    let options_input = input.get("options").cloned().unwrap_or_else(|| json!({}));
    if let Some(system) = options_input.get("systemPrompt").and_then(Value::as_str) {
        initial.system_prompt = Some(system.to_owned());
    }
    if let Some(model) = options_input.get("model").and_then(Value::as_str) {
        initial.model = Some(model_for(model));
    }
    if let Some(level) = options_input.get("thinkingLevel").and_then(Value::as_str) {
        initial.thinking_level = serde_json::from_value(json!(level)).expect("thinking");
    }
    if let Some(tools) = options_input.get("tools") {
        initial.tools = pick(tools);
    }
    if let Some(messages) = options_input.get("messages") {
        initial.messages = parse_messages(messages);
    }

    let mut options = AgentOptions::new(fixture.stream_fn);
    options.initial_state = initial;
    options.hooks = Arc::new(hooks);
    if let Some(mode) = options_input.get("steeringMode").and_then(Value::as_str) {
        options.steering_mode = queue_mode(Some(&Value::String(mode.to_owned())));
    }
    if let Some(mode) = options_input.get("followUpMode").and_then(Value::as_str) {
        options.follow_up_mode = queue_mode(Some(&Value::String(mode.to_owned())));
    }
    if let Some(mode) = options_input.get("toolExecution").and_then(Value::as_str) {
        options.tool_execution = if mode == "sequential" {
            ovo_agent::ToolExecutionMode::Sequential
        } else {
            ovo_agent::ToolExecutionMode::Parallel
        };
    }
    if let Some(session) = options_input.get("sessionId").and_then(Value::as_str) {
        options.stream_options.base.session_id = Some(session.to_owned());
    }
    let agent = Arc::new(Agent::new(options, Arc::new(TokioSpawn)));
    *driver.agent.lock().expect("agent ref") = Some(Arc::downgrade(&agent));

    let mut subscription = agent.subscribe(4096);
    let event_sink = Arc::clone(&events);
    let subscriber = tokio::spawn(async move {
        while let Some(item) = subscription.next().await {
            if let Ok(event) = item {
                event_sink
                    .lock()
                    .expect("events")
                    .push(snapshot_event(&event));
            }
        }
    });

    let mut results = Vec::new();
    for action in input["actions"].as_array().expect("actions") {
        let result = if let Some(text) = action.get("prompt").and_then(Value::as_str) {
            match agent.prompt_text(text, Vec::new()) {
                Ok(handle) => {
                    handle.await;
                    Value::Null
                }
                Err(error) => json!({"error":error.to_string()}),
            }
        } else if let Some(messages) = action.get("promptMessages") {
            match agent.prompt(parse_messages(messages)) {
                Ok(handle) => {
                    handle.await;
                    Value::Null
                }
                Err(error) => json!({"error":error.to_string()}),
            }
        } else if action.get("continue") == Some(&Value::Bool(true)) {
            match agent.continue_run() {
                Ok(handle) => {
                    handle.await;
                    Value::Null
                }
                Err(error) => json!({"error":error.to_string()}),
            }
        } else if let Some(message) = action.get("steer") {
            agent.steer(parse_message(message));
            Value::Null
        } else if let Some(message) = action.get("followUp") {
            agent.follow_up(parse_message(message));
            Value::Null
        } else if let Some(names) = action.get("setTools") {
            agent.set_tools(pick(names));
            Value::Null
        } else if let Some(model) = action.get("setModel").and_then(Value::as_str) {
            agent.set_model(model_for(model));
            Value::Null
        } else if let Some(level) = action.get("setThinkingLevel").and_then(Value::as_str) {
            agent.set_thinking_level(serde_json::from_value(json!(level)).expect("thinking"));
            Value::Null
        } else if let Some(session) = action.get("setSessionId").and_then(Value::as_str) {
            agent.set_session_id(Some(session.to_owned()));
            Value::Null
        } else if let Some(messages) = action.get("replaceMessages") {
            agent.replace_messages(parse_messages(messages));
            Value::Null
        } else if action.get("reset") == Some(&Value::Bool(true)) {
            match agent.reset() {
                Ok(()) => Value::Null,
                Err(error) => json!({"error":error.to_string()}),
            }
        } else {
            agent.abort();
            Value::Null
        };
        results.push(result);
    }
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    let state = snapshot_state(&agent);
    subscriber.abort();
    let _ = subscriber.await;
    json!({
        "events": events.lock().expect("events").clone(),
        "requests": requests.lock().expect("requests").clone(),
        "hooks": hook_calls.lock().expect("hooks").clone(),
        "agentErrors": driver.agent_errors.lock().expect("agent errors").clone(),
        "results": results,
        "executed": driver.executed.lock().expect("executed").clone(),
        "state": state,
    })
}

/// parity: AGENT-STATE
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agent_vectors() {
    let mut failures = Vec::new();
    for case in vector_cases("vectors/agent/agent.json") {
        let case = &case;
        let actual = mask(run_agent_case(case).await);
        let expected = mask(case["expected"].clone());
        if !js_value_eq(&actual, &expected) {
            let mut diffs = Vec::new();
            all_diffs(&actual, &expected, "$", &mut diffs);
            failures.push(format!("{}\n{}", case["name"], diffs.join("\n")));
        }
    }
    if !failures.is_empty() {
        let diff_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../lane-work/ovom2a/vector-diffs-round2-agent.md");
        let mut report = String::from("# Round-2 vector diffs\n\n## agent\n\n");
        for failure in &failures {
            report.push_str("```\n");
            report.push_str(failure);
            report.push_str("\n```\n\n");
        }
        std::fs::write(diff_path, report).expect("write vector diffs");
    }
    assert!(
        failures.is_empty(),
        "{} failing vector cases:\n{}",
        failures.len(),
        failures.join("\n\n")
    );
}
