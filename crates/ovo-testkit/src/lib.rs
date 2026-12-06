//! `ovo-testkit` — test-only helpers for the ovo agent harness:
//! the scripted [`faux`] provider and the parity [`support`] loaders.
#![allow(clippy::panic, reason = "test helpers report failures by panicking")]

#[cfg(test)]
use futures as _;

pub mod faux;
pub mod support;
