//! Compaction serialization fuzz: arbitrary message JSON must never panic
//! model-message conversion, conversation serialization, or file-op extraction.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_agent::AgentMessage;
use ovo_harness::compaction::{
    FileOperations, compute_file_lists, extract_file_ops_from_message, format_file_operations,
    serialize_conversation,
};
use ovo_harness::convert::convert_to_llm;

fn exercise_file_ops(map: &serde_json::Map<String, serde_json::Value>, ops: &mut FileOperations) {
    extract_file_ops_from_message(map, ops);
    let (read, modified) = compute_file_lists(ops);
    let _ = format_file_operations(&read, &modified);
}

fuzz_target!(|bytes: &[u8]| {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return;
    };
    let Ok(value) = ovo_ai::json::from_str::<serde_json::Value>(text) else {
        return;
    };
    let values: Vec<serde_json::Value> = match value {
        serde_json::Value::Array(items) => items,
        item => vec![item],
    };
    let mut agent_messages = Vec::new();
    let mut raw_ops = FileOperations::default();
    for value in values {
        if let serde_json::Value::Object(ref map) = value {
            exercise_file_ops(map, &mut raw_ops);
        }
        if let Ok(message) = serde_json::from_value::<AgentMessage>(value)
            && let Some(serde_json::Value::Object(map)) = ovo_ai::json::to_string(&message)
                .ok()
                .and_then(|encoded| ovo_ai::json::from_str::<serde_json::Value>(&encoded).ok())
        {
            agent_messages.push(message);
            let mut typed_ops = FileOperations::default();
            exercise_file_ops(&map, &mut typed_ops);
        }
    }
    let llm = convert_to_llm(&agent_messages);
    let _ = serialize_conversation(&llm);
});
