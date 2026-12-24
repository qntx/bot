//! `/// parity: JSON-EVENTS` and `/// parity: JSON-MODE` — replay the
//! upstream JSON-mode vectors against the compiled `ovo` binary.

#![expect(
    clippy::tests_outside_test_module,
    clippy::print_stdout,
    reason = "the vector replay orchestrates subprocesses against frozen shapes"
)]

mod common;

use serde_json::Value;

fn run_acceptance(acceptance: &str) {
    let cases = ovo_testkit::support::vector_cases("vectors/harness/json.json");
    let selected: Vec<Value> = cases
        .into_iter()
        .filter(|case| {
            case.get("input")
                .and_then(|input| input.get("acceptance"))
                .and_then(Value::as_str)
                == Some(acceptance)
        })
        .collect();
    assert!(!selected.is_empty(), "no {acceptance} cases");
    let mut failures = Vec::new();
    for case in &selected {
        if let Err(failure) = common::run_case(case) {
            println!("{failure}");
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed", failures.len());
}

/// parity: JSON-EVENTS
#[test]
fn json_events_match_pi() {
    run_acceptance("events");
}

/// parity: JSON-MODE
#[test]
fn json_mode_matches_pi() {
    run_acceptance("mode");
}

#[test]
fn json_comparison_rejects_null_fields_and_crlf() {
    for actual in ["{\"message\":null}\n", "{\"partial\":null}\n", "{}\r\n"] {
        let mut diffs = Vec::new();
        common::compare_json_stdout(
            "stdout",
            actual,
            "{}\n",
            std::path::Path::new("/root"),
            "encoded",
            &mut diffs,
        );
        assert!(!diffs.is_empty(), "accepted {actual:?}");
    }
}
