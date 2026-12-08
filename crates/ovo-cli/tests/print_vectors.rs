//! `/// parity: HARNESS-PRINT` — replay the upstream print-mode vectors
//! against the compiled `ovo` binary.

#![expect(
    clippy::expect_used,
    clippy::tests_outside_test_module,
    reason = "the vector replay orchestrates subprocesses against frozen shapes"
)]

mod common;

#[test]
fn print_vectors() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/print.json");
    let mut failures = Vec::new();
    for case in &cases {
        if let Err(failure) = common::run_case(case) {
            println!("{failure}");
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed", failures.len());
}
