//! Deterministic `Sources` and message builders for unit tests.

#![expect(clippy::panic, reason = "test helpers fail loudly")]
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use ovo_agent::AgentMessage;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::UserMessage;

use crate::sources::Sources;

/// Fixed clock and sequential uuid generator.
pub(crate) struct TestSources {
    pub now: AtomicI64,
    pub counter: AtomicI64,
}

impl TestSources {
    pub(crate) fn start(now: i64) -> Arc<Self> {
        Arc::new(Self {
            now: AtomicI64::new(now),
            counter: AtomicI64::new(0),
        })
    }
}

impl Sources for TestSources {
    fn now_ms(&self) -> i64 {
        self.now.load(Ordering::Relaxed)
    }

    fn random_uuid(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{n:08x}-0000-4000-8000-000000000000")
    }

    fn uuid_v7(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{n:08x}-0000-7000-8000-000000000000")
    }
}

pub(crate) fn user(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage {
        content: TextOrBlocksWithImages::Text(text.to_owned()),
        timestamp: 0,
    })
}

pub(crate) fn user_entry(session: &mut crate::session::Session, text: &str) -> String {
    session
        .append(crate::session::NewEntry::Message(user(text)))
        .unwrap_or_else(|error| panic_test(&error))
}

fn panic_test(error: &dyn std::fmt::Display) -> ! {
    panic!("append failed: {error}")
}
