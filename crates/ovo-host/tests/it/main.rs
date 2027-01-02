//! Integration tests for host session assembly.

#![expect(
    clippy::expect_used,
    clippy::tests_outside_test_module,
    reason = "integration tests orchestrate fixed-shape host startup inputs"
)]

mod agent_proxy;
mod catalog;
mod start;
