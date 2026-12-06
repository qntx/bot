//! Frozen agent-loop vector replay.

use std::sync::Arc;

use futures::StreamExt;
use ovo_agent::{
    AgentContext, AgentLoopConfig, QueueMode, RunToolCallOptions, agent_loop, agent_loop_continue,
    run_tool_call,
};
use ovo_ai::types::content::ToolCall;
use ovo_ai::types::message::AssistantMessage;
use proptest as _;
use serde_json::{Value, json};
use thiserror as _;
use tokio_util::sync::CancellationToken;
use tracing as _;

use crate::support::*;

fn remove_180_entries(value: &Value, ids: &[String]) -> Value {
    match value {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .filter(|item| {
                    if let Some(object) = item.as_object() {
                        if let Some(event) = object.get("event").and_then(Value::as_object) {
                            if event
                                .get("toolCallId")
                                .and_then(Value::as_str)
                                .is_some_and(|id| ids.iter().any(|x| x == id))
                            {
                                return false;
                            }
                            if event
                                .get("message")
                                .and_then(Value::as_object)
                                .and_then(|m| m.get("toolCallId"))
                                .and_then(Value::as_str)
                                .is_some_and(|id| ids.iter().any(|x| x == id))
                            {
                                return false;
                            }
                        }
                        if object.get("role").and_then(Value::as_str) == Some("toolResult")
                            && object
                                .get("toolCallId")
                                .and_then(Value::as_str)
                                .is_some_and(|id| ids.iter().any(|x| x == id))
                        {
                            return false;
                        }
                    }
                    true
                })
                .map(|item| remove_180_entries(item, ids))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, child)| {
                    let mut child = remove_180_entries(child, ids);
                    if matches!(
                        key.as_str(),
                        "roles" | "contextRoles" | "out" | "newMessages"
                    ) && let Some(array) = child.as_array_mut()
                    {
                        for _ in ids {
                            if let Some(index) = array.iter().rposition(|role| role == "toolResult")
                            {
                                array.remove(index);
                            }
                        }
                    }
                    (key.clone(), child)
                })
                .collect(),
        ),
        scalar => scalar.clone(),
    }
}

fn assert_180_behaviour(actual: &Value, ids: &[String]) -> Option<String> {
    let trace = actual.get("trace").and_then(Value::as_array)?;
    let events = trace
        .iter()
        .filter_map(|entry| entry.get("event"))
        .collect::<Vec<_>>();
    let starts = events
        .iter()
        .filter(|event| event.get("type").and_then(Value::as_str) == Some("tool_execution_start"))
        .filter_map(|event| event.get("toolCallId").and_then(Value::as_str))
        .collect::<Vec<_>>();
    let expected_starts = vec!["tool-1", "tool-2", "tool-3"];
    if starts != expected_starts {
        return Some(format!(
            "1.8.0 starts actual {starts:?} expected {expected_starts:?}"
        ));
    }
    for id in ids {
        let end = events.iter().find(|event| {
            event.get("type").and_then(Value::as_str) == Some("tool_execution_end")
                && event.get("toolCallId").and_then(Value::as_str) == Some(id)
        });
        let Some(end) = end else {
            return Some(format!("1.8.0 missing tool_execution_end for {id}"));
        };
        let text = end
            .pointer("/result/content/0/text")
            .and_then(Value::as_str);
        if end.get("isError") != Some(&Value::Bool(true)) || text != Some("Operation aborted") {
            return Some(format!("1.8.0 wrong end for {id}: {end:?}"));
        }
        let result_message = events.iter().any(|event| {
            event.get("type").and_then(Value::as_str) == Some("message_end")
                && event.pointer("/message/role").and_then(Value::as_str) == Some("toolResult")
                && event.pointer("/message/toolCallId").and_then(Value::as_str) == Some(id)
                && event
                    .pointer("/message/content/0/text")
                    .and_then(Value::as_str)
                    == Some("Operation aborted")
        });
        if !result_message {
            return Some(format!("1.8.0 missing toolResult message for {id}"));
        }
    }
    None
}

fn model_fixture(
    fixture: &FauxFixture,
) -> Arc<dyn Fn(&str) -> ovo_ai::types::model::Model + Send + Sync> {
    let models = fixture.faux.models().to_vec();
    Arc::new(move |id| {
        models
            .iter()
            .find(|model| model.id == id)
            .cloned()
            .expect("faux model")
    })
}

async fn run_loop_case(case: &Value) -> Value {
    let input = &case["input"];
    let trace_values = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let trace_clone = Arc::clone(&trace_values);
    let record: Arc<dyn Fn(Value) + Send + Sync> =
        Arc::new(move |entry| trace_clone.lock().expect("trace").push(entry));
    let token = CancellationToken::new();
    let hook_spec = input.get("hooks").cloned().unwrap_or_else(|| json!({}));
    let steering = Arc::new(MessageQueue::new(
        queue_mode(hook_spec.pointer("/steering/mode")),
        hook_spec
            .pointer("/steering/initial")
            .map(parse_messages)
            .unwrap_or_default(),
    ));
    let follow_ups = Arc::new(MessageQueue::new(
        queue_mode(hook_spec.pointer("/followUp/mode")),
        hook_spec
            .pointer("/followUp/initial")
            .map(parse_messages)
            .unwrap_or_default(),
    ));
    let driver = Arc::new(Driver::new(token.clone(), steering, follow_ups));
    let fixture = make_stream_fn(
        input["responses"].as_array().expect("responses").clone(),
        Arc::clone(&driver),
        record.clone(),
    );
    let models = model_fixture(&fixture);
    let mut hooks = VectorHooks::new(
        hook_spec,
        Arc::clone(&driver),
        models.clone(),
        record.clone(),
    );
    hooks.serve_queues = true;

    let tools = input["context"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|spec| SpecTool::new(spec, Arc::clone(&driver)))
        .collect::<Vec<_>>();
    let context = AgentContext::new(parse_messages(&input["context"]["messages"]), tools);
    let model_id = input
        .pointer("/config/model")
        .and_then(Value::as_str)
        .unwrap_or("faux-1");
    let mut config = AgentLoopConfig::new(models(model_id));
    if let Some(reasoning) = input.pointer("/config/reasoning").and_then(Value::as_str) {
        config.stream_options.reasoning =
            serde_json::from_value(json!(reasoning)).expect("reasoning");
    }
    if let Some(api_key) = input.pointer("/config/apiKey").and_then(Value::as_str) {
        config.stream_options.base.api_key = Some(secrecy::SecretString::from(api_key.to_owned()));
    }
    if let Some(session_id) = input.pointer("/config/sessionId").and_then(Value::as_str) {
        config.stream_options.base.session_id = Some(session_id.to_owned());
    }
    if let Some(mode) = input
        .pointer("/config/toolExecution")
        .and_then(Value::as_str)
    {
        config.tool_execution = if mode == "sequential" {
            ovo_agent::ToolExecutionMode::Sequential
        } else {
            ovo_agent::ToolExecutionMode::Parallel
        };
    }
    config.hooks = Arc::new(hooks);

    let stream_fn = fixture.stream_fn;
    let mut stream = if input["mode"] == "loop" {
        agent_loop(
            parse_messages(&input["prompts"]),
            context,
            config,
            token,
            stream_fn,
        )
    } else {
        match agent_loop_continue(context, config, token, stream_fn) {
            Ok(stream) => stream,
            Err(error) => {
                return json!({"error":error.to_string(),"trace":trace_values.lock().expect("trace").clone()});
            }
        }
    };
    while let Some(event) = stream.next().await {
        record(json!({"event":snapshot_event(&event)}));
    }
    json!({"trace":trace_values.lock().expect("trace").clone(),"executed":driver.executed.lock().expect("executed").clone()})
}

async fn run_tool_call_case(case: &Value) -> Value {
    let input = &case["input"];
    let outcomes = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let trace_values = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let trace_clone = Arc::clone(&trace_values);
    let record: Arc<dyn Fn(Value) + Send + Sync> =
        Arc::new(move |entry| trace_clone.lock().expect("trace").push(entry));
    let token = CancellationToken::new();
    let steering = Arc::new(MessageQueue::new(QueueMode::OneAtATime, Vec::new()));
    let follow_ups = Arc::new(MessageQueue::new(QueueMode::OneAtATime, Vec::new()));
    let driver = Arc::new(Driver::new(token.clone(), steering, follow_ups));
    let tools = input["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|spec| SpecTool::new(spec, Arc::clone(&driver)))
        .collect::<Vec<_>>();
    let assistant_message: AssistantMessage = serde_json::from_value(json!({
        "role":"assistant","content":[],"api":"faux","provider":"faux","model":"faux-1",
        "usage":serde_json::to_value(zero_usage()).expect("usage"),"stopReason":"stop","timestamp":1
    }))
    .expect("assistant");
    for call in input["calls"].as_array().expect("calls") {
        let tool_call: ToolCall =
            serde_json::from_value(call["toolCall"].clone()).expect("tool call");
        let no_models: Arc<dyn Fn(&str) -> ovo_ai::types::model::Model + Send + Sync> =
            Arc::new(|_| panic!("runToolCall cases select no model"));
        let hooks = VectorHooks::new(
            call.get("hooks").cloned().unwrap_or_else(|| json!({})),
            Arc::clone(&driver),
            no_models,
            record.clone(),
        );
        let update_record = record.clone();
        let id = tool_call.id.clone();
        let update = move |partial: &ovo_agent::AgentToolResult| {
            update_record(
                json!({"update":{"toolCallId":id,"partialResult":mask(serde_json::to_value(partial).expect("partial"))}}),
            );
        };
        let context = AgentContext::new(Vec::new(), Vec::new());
        let mut options =
            RunToolCallOptions::new(&tools, &assistant_message, &context, &hooks, token.clone());
        options.on_update = Some(&update);
        let outcome = run_tool_call(&tool_call, options).await;
        outcomes
            .lock()
            .expect("outcomes")
            .push(mask(serde_json::to_value(outcome).expect("outcome")));
    }
    json!({"outcomes":outcomes.lock().expect("outcomes").clone(),"trace":trace_values.lock().expect("trace").clone(),"executed":driver.executed.lock().expect("executed").clone()})
}

/// parity: AGENT-LOOP
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn loop_vectors() {
    let mut failures = Vec::new();
    for case in vector_cases("vectors/agent/loop.json") {
        let case = &case;
        let actual = if case["input"]["mode"] == "runToolCall" {
            run_tool_call_case(case).await
        } else {
            run_loop_case(case).await
        };
        let expected = case["expected"].clone();
        let mut actual_for_compare = actual.clone();
        let mut replay_error = None;
        if let Some(ids_value) = case["input"].pointer("/upstream180/answeredOnlyIn180") {
            // re-pin 1.8.0: compare strictly after removing the 1.8.0-only entries.
            let ids = ids_value
                .as_array()
                .expect("1.8 ids")
                .iter()
                .map(|id| id.as_str().expect("id").to_owned())
                .collect::<Vec<_>>();
            replay_error = assert_180_behaviour(&actual, &ids);
            actual_for_compare = remove_180_entries(&actual, &ids);
        }
        let expected = &mask(expected);
        let actual = &mask(actual_for_compare);
        if let Some(error) = replay_error {
            failures.push(format!("{}\n1.8.0 {}", case["name"], error));
        } else if !js_value_eq(actual, expected) {
            let mut diffs = Vec::new();
            all_diffs(actual, expected, "$", &mut diffs);
            failures.push(format!("{}\n{}", case["name"], diffs.join("\n")));
        }
    }
    let diff_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../lane-work/ovom2a/vector-diffs-round2.md");
    if !failures.is_empty() {
        let mut report = String::from("# Round-2 vector diffs\n\n## loop\n\n");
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
