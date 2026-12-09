//! `/// parity: HARNESS-PRINT` — replay the upstream print-mode vectors
//! against the compiled `ovo` binary.

#![expect(
    clippy::tests_outside_test_module,
    clippy::print_stdout,
    reason = "the vector replay orchestrates subprocesses against frozen shapes"
)]

mod common;

use serde_json::Value;

fn print_vector_cases(cases: &[Value]) {
    let mut failures = Vec::new();
    for case in cases {
        if let Err(failure) = common::run_case(case) {
            println!("{failure}");
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed", failures.len());
}

/// parity: HARNESS-PRINT
#[test]
fn print_vectors() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/print.json");
    print_vector_cases(&cases);
}

/// parity: HARNESS-COMPACTION-PRINT
#[test]
fn compaction_print_vectors() {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/compaction-print.json");
    print_vector_cases(&cases);
}
