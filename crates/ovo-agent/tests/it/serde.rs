//! Serde round trips for every message and event in the agent vectors.

use ovo_agent::{AgentEvent, AgentMessage};
use proptest as _;
use serde_json::Value;
use thiserror as _;
use tracing as _;

use crate::support::{js_value_eq, vector};

fn strip_partial(mut value: Value) -> Value {
    if value.get("type").and_then(Value::as_str) == Some("message_update")
        && let Some(event) = value
            .get_mut("assistantMessageEvent")
            .and_then(Value::as_object_mut)
    {
        event.shift_remove("partial");
    }
    value
}

fn check_event(value: &Value, failures: &mut Vec<String>, path: &str) {
    let event: AgentEvent = match serde_json::from_value(value.clone()) {
        Ok(event) => event,
        Err(error) => {
            failures.push(format!("{path}: event decode {error}: {value}"));
            return;
        }
    };
    let serialized = match ovo_ai::json::to_string(&event)
        .map_err(|e| e.to_string())
        .and_then(|text| ovo_ai::json::from_str::<Value>(&text).map_err(|e| e.to_string()))
    {
        Ok(serialized) => serialized,
        Err(error) => {
            failures.push(format!("{path}: event encode {error}"));
            return;
        }
    };
    if matches!(event, AgentEvent::MessageUpdate { .. }) {
        let partial = serialized.pointer("/assistantMessageEvent/partial");
        if partial != serialized.get("message") {
            failures.push(format!(
                "{path}: serialized message_update partial differs from message"
            ));
        }
    }
    if !js_value_eq(&strip_partial(serialized), &strip_partial(value.clone())) {
        failures.push(format!("{path}: event round trip differs"));
    }
}

fn walk(value: &Value, failures: &mut Vec<String>, path: &str) {
    if let Some(object) = value.as_object() {
        if object.get("role").and_then(Value::as_str).is_some() {
            match serde_json::from_value::<AgentMessage>(value.clone()) {
                Ok(message) => match ovo_ai::json::to_string(&message)
                    .map_err(|e| e.to_string())
                    .and_then(|text| {
                        ovo_ai::json::from_str::<Value>(&text).map_err(|e| e.to_string())
                    }) {
                    Ok(serialized) if js_value_eq(&serialized, value) => {}
                    Ok(_) => failures.push(format!("{path}: message round trip differs")),
                    Err(error) => failures.push(format!("{path}: message encode {error}")),
                },
                Err(error) => failures.push(format!("{path}: message decode {error}: {value}")),
            }
        }
        if object
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| {
                matches!(
                    kind,
                    "agent_start"
                        | "agent_end"
                        | "turn_start"
                        | "turn_end"
                        | "message_start"
                        | "message_update"
                        | "message_end"
                        | "tool_execution_start"
                        | "tool_execution_update"
                        | "tool_execution_end"
                )
            })
        {
            check_event(value, failures, path);
        }
        for (key, child) in object {
            walk(child, failures, &format!("{path}.{key}"));
        }
    } else if let Some(array) = value.as_array() {
        for (index, child) in array.iter().enumerate() {
            walk(child, failures, &format!("{path}[{index}]"));
        }
    }
}

/// parity: AGENT-TYPES-SERDE
#[test]
fn vector_messages_and_events_round_trip() {
    let mut failures = Vec::new();
    let loop_vectors = vector("vectors/agent/loop.json");
    walk(&loop_vectors, &mut failures, "loop.json");
    let agent_vectors = vector("vectors/agent/agent.json");
    walk(&agent_vectors, &mut failures, "agent.json");
    assert!(
        failures.is_empty(),
        "{} serde failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
