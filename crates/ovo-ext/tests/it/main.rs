//! In-process extension API tests.

#![expect(
    clippy::tests_outside_test_module,
    clippy::panic,
    clippy::expect_used,
    clippy::indexing_slicing,
    reason = "integration tests check fixed registrations and panic on unexpected calls"
)]

mod registrar;
