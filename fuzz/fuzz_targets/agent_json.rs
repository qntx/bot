//! Round-trip fuzzing for agent event/message JSON.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_agent::{AgentEvent, AgentMessage};

fuzz_target!(|bytes: &[u8]| {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return;
    };
    if let Ok(event) = ovo_ai::json::from_str::<AgentEvent>(text) {
        let encoded = ovo_ai::json::to_string(&event).expect("event serialization");
        let reparsed = ovo_ai::json::from_str::<AgentEvent>(&encoded).expect("event reparse");
        assert_eq!(event, reparsed);
    }
    if let Ok(message) = ovo_ai::json::from_str::<AgentMessage>(text) {
        let encoded = ovo_ai::json::to_string(&message).expect("message serialization");
        let reparsed = ovo_ai::json::from_str::<AgentMessage>(&encoded).expect("message reparse");
        assert_eq!(message, reparsed);
    }
});
