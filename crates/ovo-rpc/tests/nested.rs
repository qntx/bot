//! Wire serialization checks for nested tool execution events (`TOOL-NESTED`).

#![expect(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::tests_outside_test_module,
    reason = "RPC integration test verifies nested tool event wire JSON"
)]

use ovo_agent::AgentToolResult;
use ovo_ai::types::message::{NestedToolCallRecord, NestedToolCallStatus, NestedToolCalls};
use ovo_harness::SessionEvent;
use ovo_rpc::to_json_event;
use serde_json::{Value, json};

/// parity: TOOL-NESTED
#[test]
fn extension_nested_event_wire() {
    let encode = |event: &SessionEvent| -> Value {
        let projected = to_json_event(event).expect("project event");
        let text = ovo_ai::json::to_string(&projected).expect("encode json");
        serde_json::from_str(&text).expect("decode json")
    };

    let mut root_result = AgentToolResult::text("done");
    root_result.nested_calls = Some(NestedToolCalls {
        complete: true,
        calls: vec![NestedToolCallRecord {
            id: "root-1/1".to_owned(),
            name: "child".to_owned(),
            arguments: Some(json!({"x": 1}).as_object().expect("object").clone()),
            arguments_bytes: None,
            status: NestedToolCallStatus::Ok,
            duration_ms: Some(4),
            error: None,
        }],
    });

    let root_start: SessionEvent = serde_json::from_value(json!({
        "type": "tool_execution_start",
        "toolCallId": "root-1",
        "toolName": "parent",
        "args": {}
    }))
    .expect("root start");
    let root_start_json = encode(&root_start);
    assert!(root_start_json.get("parentToolCallId").is_none());

    let nested_start: SessionEvent = serde_json::from_value(json!({
        "type": "tool_execution_start",
        "toolCallId": "root-1/1",
        "toolName": "child",
        "args": {"x": 1},
        "parentToolCallId": "root-1"
    }))
    .expect("nested start");
    let nested_start_json = encode(&nested_start);
    assert_eq!(nested_start_json["parentToolCallId"], "root-1");
    assert_eq!(nested_start_json["toolCallId"], "root-1/1");

    let nested_update: SessionEvent = serde_json::from_value(json!({
        "type": "tool_execution_update",
        "toolCallId": "root-1/1",
        "toolName": "child",
        "args": {"x": 1},
        "partialResult": {"content": [{"type": "text", "text": "half"}]},
        "parentToolCallId": "root-1"
    }))
    .expect("nested update");
    let nested_update_json = encode(&nested_update);
    assert_eq!(nested_update_json["parentToolCallId"], "root-1");

    let root_end: SessionEvent = serde_json::from_value(json!({
        "type": "tool_execution_end",
        "toolCallId": "root-1",
        "toolName": "parent",
        "result": serde_json::to_value(&root_result).expect("result json"),
        "isError": false,
        "durationMs": 12
    }))
    .expect("root end");
    let root_end_json = encode(&root_end);
    assert!(root_end_json.get("parentToolCallId").is_none());
    assert_eq!(root_end_json["result"]["nestedCalls"]["complete"], true);
    assert_eq!(
        root_end_json["result"]["nestedCalls"]["calls"][0]["id"],
        "root-1/1"
    );
}
