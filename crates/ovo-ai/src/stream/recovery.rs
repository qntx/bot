//! Streaming form of the live retry and context-overflow checks. The same
//! patterns can span arbitrarily many chunks, so a suffix window is not enough.

use std::sync::LazyLock;

use regex_automata::hybrid::LazyStateID;
use regex_automata::hybrid::dfa::{Cache, DFA};
use regex_automata::{Input, MatchKind};

use crate::types::message::ErrorClassification;
use crate::{overflow, retry};

// Compile only the states visited by a response. Building the full product of
// the Unicode patterns would block the executor on the first HTTP error.
static RULES: LazyLock<Option<DFA>> = LazyLock::new(|| {
    DFA::builder()
        .configure(DFA::config().match_kind(MatchKind::All))
        .build_many(&[
            retry::NON_RETRYABLE.as_ref()?.as_str(),
            retry::RETRYABLE.as_ref()?.as_str(),
            overflow::NON_OVERFLOW.as_ref()?.as_str(),
            overflow::OVERFLOW.as_ref()?.as_str(),
            overflow::CEREBRAS.as_ref()?.as_str(),
        ])
        .ok()
});

const LIMIT: &str = "Provider recovery matcher exceeded its limits";

#[derive(Clone)]
pub(crate) struct Recovery {
    rules: &'static DFA,
    cache: Box<Cache>,
    state: LazyStateID,
    matched: [bool; 5],
}

impl Recovery {
    pub(crate) fn new(prefix: &str) -> Result<Self, &'static str> {
        let rules = RULES
            .as_ref()
            .ok_or("Cannot initialize provider recovery patterns")?;
        let mut cache = Box::new(rules.create_cache());
        let state = rules
            .start_state_forward(&mut cache, &Input::new(""))
            .map_err(|_| LIMIT)?;
        let mut scan = Self {
            rules,
            cache,
            state,
            matched: [false; 5],
        };
        scan.push(prefix)?;
        Ok(scan)
    }

    pub(crate) fn push(&mut self, text: &str) -> Result<(), &'static str> {
        for byte in text.bytes() {
            self.state = self
                .rules
                .next_state(&mut self.cache, self.state, byte)
                .map_err(|_| LIMIT)?;
            self.record();
        }
        Ok(())
    }

    fn record(&mut self) {
        if !self.state.is_match() {
            return;
        }
        for index in 0..self.rules.match_len(&self.cache, self.state) {
            let pattern = self.rules.match_pattern(&self.cache, self.state, index);
            if let Some(found) = self.matched.get_mut(pattern.as_usize()) {
                *found = true;
            }
        }
    }

    pub(crate) fn finish(mut self) -> Result<ErrorClassification, &'static str> {
        // DFA matches are delayed one byte; only EOF satisfies end anchors.
        self.state = self
            .rules
            .next_eoi_state(&mut self.cache, self.state)
            .map_err(|_| LIMIT)?;
        self.record();
        let [deny, retry, excluded, overflow, cerebras] = self.matched;
        Ok(ErrorClassification {
            retryable: !deny && retry,
            overflow: overflow::from_matches(excluded, overflow, cerebras),
        })
    }
}
