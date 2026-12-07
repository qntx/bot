//! Integration tests for `ovo-schema`, kept in a single binary.

#![allow(
    unused_crate_dependencies,
    reason = "test binaries only use part of the dependency set"
)]
#![allow(clippy::panic, reason = "integration tests fail by panicking")]
#![allow(
    clippy::indexing_slicing,
    reason = "vector replays index fixed-shape case tables"
)]
#![allow(
    clippy::tests_outside_test_module,
    reason = "integration test files are test modules"
)]

mod schema;
