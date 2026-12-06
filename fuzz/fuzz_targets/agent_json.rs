//! Round-trip fuzzing for agent event/message JSON: serializing a parsed
//! value, parsing it back and serializing again yields the same bytes.
//! (Structural equality is too strict: raw JSON in custom messages keeps
//! `1e6` as a float, which JSON.stringify writes as `1000000` and reparses
//! as an integer, the same JS value.)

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
        let reencoded = ovo_ai::json::to_string(&reparsed).expect("event reserialization");
        assert_eq!(encoded, reencoded);
    }
    if let Ok(message) = ovo_ai::json::from_str::<AgentMessage>(text) {
        let encoded = ovo_ai::json::to_string(&message).expect("message serialization");
        let reparsed = ovo_ai::json::from_str::<AgentMessage>(&encoded).expect("message reparse");
        let reencoded = ovo_ai::json::to_string(&reparsed).expect("message reserialization");
        assert_eq!(encoded, reencoded);
    }
});
